"""Looped decoders (Inkling 2 Mini) as translator sources.

Inkling 2 Mini runs its middle layers several times per token: layers 6-17 run three
times, so one forward makes 48 layer visits from 24 layer modules. Each pass of the loop
keeps its own cache layers, every layer reads its input through an attention over the
finished 6-layer blocks instead of one residual stream, and keys and values pass through
short convolutions. ``translator.hf.ModelInterface`` assumes one call per layer module and
one input per layer, so looped models use ``LoopedSource`` here for reading streams and
``looped_target.LoopedTarget`` for writing their cache.

A looped source's streams are the normed embedding output followed by the output of every
layer visit in call order (``1 + total_num_hidden_layers`` streams: 49 for Inkling 2 Mini).
Visit ``v`` is layer ``visit_layers(config)[v]``; ``visit_label`` names it.
"""

from __future__ import annotations

import torch

from speculative_encoding.translator.model import SourceGeometry

# The released checkpoint ships no generation prompt and defaults to thinking effort 0.9.
# The translator's chat rendering (``prompts.chat_layout``) needs a generation prompt that
# extends the rendered assistant prefix, and documents are read without thinking, so
# looped-family tokenizers get these two edits (the interp study renders the same way:
# ``reasoning_effort="none"`` plus the answer header).
ANSWER_HEADER = "<|message_model|><|content_text|>"
_DEFAULT_EFFORT = ("reasoning_effort if reasoning_effort is defined and reasoning_effort "
                   "is not none else 0.9")
_NO_EFFORT = ("reasoning_effort if reasoning_effort is defined and reasoning_effort "
              "is not none else \"none\"")
_GENERATION = "{%- if add_generation_prompt -%}{{- \"" + ANSWER_HEADER + "\" -}}{%- endif -%}"


def is_looped(config) -> bool:
    text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    return int(getattr(text, "loop_num_passes", 1) or 1) > 1


def visit_layers(config) -> list[int]:
    """The layer module index of every layer visit, in call order."""

    text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    start, end = int(text.loop_layer_index_start), int(text.loop_layer_index_end)
    passes, layers = int(text.loop_num_passes), int(text.num_hidden_layers)
    return [*range(start), *(list(range(start, end)) * passes), *range(end, layers)]


def visit_label(config, visit: int) -> str:
    """``"L14 pass 3"`` for a looped visit, ``"L20"`` outside the loop."""

    text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    start, end = int(text.loop_layer_index_start), int(text.loop_layer_index_end)
    layer = visit_layers(config)[visit]
    if not start <= layer < end:
        return f"L{layer}"
    return f"L{layer} pass {(visit - start) // (end - start) + 1}"


def source_streams(config) -> int:
    return 1 + len(visit_layers(config))


def patch_chat_template(tokenizer):
    """Add the generation prompt and default thinking effort ``"none"`` (see above)."""

    template = tokenizer.chat_template
    if isinstance(template, str) and template.endswith(_GENERATION) and _NO_EFFORT in template:
        return tokenizer  # already patched
    if not isinstance(template, str) or _DEFAULT_EFFORT not in template:
        raise ValueError("unexpected looped-model chat template: its thinking-effort default "
                         "changed; update speculative_encoding.looped")
    tokenizer.chat_template = template.replace(_DEFAULT_EFFORT, _NO_EFFORT) + _GENERATION
    return tokenizer


class SelfCheckError(RuntimeError):
    """The captured visits do not reproduce the model's own hidden states."""


class LoopedSource:
    """What the translator reads from a looped source model: its streams for a document.

    Exposes the attributes ``models.load_catalog`` and ``api.SpeculativeEncoder`` read from
    a ``ModelInterface`` (``model``, ``layers``, ``width``, ``dtype``, ``source_geometry``),
    and ``source_rows_host``, which ``models.source_rows_host`` dispatches to. It has no
    cache writer: ``target_geometry`` raises."""

    is_source_only = True
    # Prefill chunk (tokens per forward against the cache) for source_rows_host.
    chunk = 2048

    def __init__(self, model: torch.nn.Module, name: str | None = None, *, check: bool = True):
        self.model = model
        self.name = name or getattr(model.config, "_name_or_path", None) or type(model).__name__
        decoder = model.get_decoder() if hasattr(model, "get_decoder") else model.model
        if not hasattr(decoder, "layers"):
            decoder = getattr(decoder, "language_model", decoder)
        if not hasattr(decoder, "layers"):
            raise SelfCheckError(f"{self.name}: cannot find decoder layers")
        self.decoder, self.layers = decoder, decoder.layers
        self.config = decoder.config
        if not is_looped(self.config):
            raise ValueError(f"{self.name} is not a looped model: use ModelInterface")
        self.visits = visit_layers(self.config)
        # Read by models.load_catalog's report and api's target-only paths.
        self.kv_layers, self.cache_layers = (), 0
        self.all_full_attention = False
        self.layer_types = tuple(self.config.layer_types)
        self.check_report = None
        if check:
            self.self_check()

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def dtype(self):
        return next(self.decoder.parameters()).dtype

    @property
    def width(self):
        return int(self.config.hidden_size)

    def source_geometry(self) -> SourceGeometry:
        return SourceGeometry(1 + len(self.visits), self.width)

    def target_geometry(self):
        raise NotImplementedError(
            f"{self.name}: use looped_target.LoopedTarget (or load_looped(..., target=True)) "
            "for target geometry and cache writing")

    def embed(self, ids):
        return self.model.get_input_embeddings()(ids)

    def probe_ids(self, count):
        vocab = int(getattr(self.config, "unpadded_vocab_size", None)
                    or self.model.get_input_embeddings().num_embeddings)
        generator = torch.Generator(device="cpu").manual_seed(1000 + count)
        return torch.randint(vocab // 4, max(vocab // 4 + 1, vocab // 2), (count,),
                             generator=generator).to(self.device)

    def _visit(self, ids, write, chunk: int | None = None):
        """Forward over ``ids``; ``write(stream, start, value [tokens, width])`` gets the
        embedding output (stream 0) and every visit's output (streams 1..) for the tokens
        from ``start``. Longer than ``chunk`` tokens, the forward runs in chunks against the
        model's own cache (its K/V and short-convolution states): Inkling's Hugging Face
        attention is eager only, and one 8k-token forward materializes 6 GB of logits per
        visit."""

        ids = ids.reshape(-1).to(self.device)
        tokens = int(ids.numel())
        chunk = tokens if chunk is None else max(1, int(chunk))
        state = {"calls": 0, "start": 0}

        def after(module, args, output):
            state["calls"] += 1
            value = output[0] if isinstance(output, tuple) else output
            write(1 + (state["calls"] - 1) % len(self.visits), state["start"], value[0])

        write(0, 0, self.embed(ids.reshape(1, -1))[0])
        hooks = [layer.register_forward_hook(after) for layer in self.layers]
        try:
            if tokens <= chunk:
                self.decoder(input_ids=ids.reshape(1, -1), use_cache=False)
            else:
                from transformers import DynamicCache

                cache = DynamicCache(config=self.config)
                for start in range(0, tokens, chunk):
                    state["start"] = start
                    part = ids[start:start + chunk].reshape(1, -1)
                    positions = torch.arange(start, start + part.shape[1], device=self.device)
                    self.decoder(input_ids=part, position_ids=positions.reshape(1, -1),
                                 cache=cache, use_cache=True)
                del cache
        finally:
            for hook in hooks:
                hook.remove()
        forwards = -(-tokens // chunk)
        if state["calls"] != forwards * len(self.visits):
            raise SelfCheckError(f"{self.name}: {state['calls']} layer calls over {forwards} "
                                 f"forwards, expected {len(self.visits)} visits each")

    @torch.no_grad()
    def read_hidden_states(self, ids, chunk: int | None = None) -> torch.Tensor:
        """Source streams ``[tokens, 1 + visits, width]``."""

        ids = ids.reshape(-1)
        out = torch.empty((int(ids.numel()), 1 + len(self.visits), self.width),
                          dtype=self.dtype, device=self.device)

        def write(stream, start, value):
            out[start:start + value.shape[0], stream] = value.detach()

        self._visit(ids, write, chunk)
        return out

    @torch.no_grad()
    def self_check(self, tokens: int = 6):
        """The captured streams must equal the model's own ``output_hidden_states`` (the
        embedding and every visit's output, except the last entry, which the model returns
        after its final block attention and norm) and visit order must match the config."""

        ids = self.probe_ids(tokens)
        rows = self.read_hidden_states(ids)
        native = self.decoder(input_ids=ids.reshape(1, -1), use_cache=False,
                              output_hidden_states=True).hidden_states
        if len(native) != rows.shape[1]:
            raise SelfCheckError(f"{self.name}: {len(native)} native hidden states, "
                                 f"{rows.shape[1]} captured streams")
        error = 0.0
        for stream in range(rows.shape[1] - 1):
            expected = native[stream][0].float()
            difference = (rows[:, stream].float() - expected).norm()
            error = max(error, float(difference / expected.norm().clamp_min(1e-6)))
        if error > 1e-5:
            raise SelfCheckError(f"{self.name}: captured streams differ from the native "
                                 f"hidden states (relative error {error:.2e})")
        self.check_report = {"dtype": str(self.dtype).replace("torch.", ""),
                             "streams": int(rows.shape[1]), "stream_error": error}
        return self.check_report

    def source_rows_host(self, header_ids, doc_ids, device):
        """``models.source_rows_host`` for a looped source: every stream captured into the
        reused pinned host buffer during one forward over header + document, header
        dropped, in chunks of ``self.chunk`` tokens."""

        from speculative_encoding.models import HostRows, pinned

        device = torch.device(device)
        ids = torch.tensor(list(header_ids) + list(doc_ids), device=self.device)
        tokens, streams = int(ids.numel()), 1 + len(self.visits)
        count = tokens * streams * self.width
        host = pinned("rows", count, self.dtype, device.type == "cuda")[:count]
        host = host.view(streams, tokens, self.width)

        def write(stream, start, value):
            host[stream, start:start + value.shape[0]].copy_(value.to(self.dtype),
                                                             non_blocking=True)

        with torch.no_grad():
            self._visit(ids, write, self.chunk)
        # The host copies run on this model's GPU, which may not be ``device``.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return HostRows(host, len(header_ids), device)


def load_looped(hf_id: str, revision: str, *, device="cuda", token=None, dtype=torch.bfloat16,
                check: bool = True, name: str | None = None, target: bool = False) -> LoopedSource:
    """Load a looped checkpoint (the multimodal wrapper; the vision tower is unused) as a
    ``LoopedSource`` (or ``LoopedTarget`` when ``target=True``). Inkling 2 Mini ships
    NVFP4/MXFP8 weights; ``dtype=torch.bfloat16`` dequantizes them on load (~53 GB on GPU)."""

    from transformers import AutoModelForMultimodalLM

    # Straight to the device: dequantized on the host first it would need 53 GB of RAM.
    model = AutoModelForMultimodalLM.from_pretrained(
        hf_id, revision=revision, token=token, dtype=dtype, trust_remote_code=False,
        device_map=str(torch.device(device)))
    model = model.requires_grad_(False).eval()
    if target:
        from speculative_encoding.looped_target import LoopedTarget

        return LoopedTarget(model, name or hf_id, check=check)
    return LoopedSource(model, name or hf_id, check=check)


__all__ = ["ANSWER_HEADER", "LoopedSource", "SelfCheckError", "is_looped", "load_looped",
           "patch_chat_template", "source_streams", "visit_label", "visit_layers"]
