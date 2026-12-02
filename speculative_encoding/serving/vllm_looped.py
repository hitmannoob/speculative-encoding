"""vLLM-native looped source capture for Inkling 2 Mini.

Hugging Face's ``LoopedSource`` dequantizes Inkling 2 Mini's NVFP4/MXFP8 experts to 52.8 GiB of
bf16 and runs eager attention (~18s at 32k tokens). The official ``vllm/vllm-openai:inkling-2-mini``
engine runs native ``FLASH_ATTN`` across all 48 looped visits, custom ``INKLING_SCONV_SWA`` short
convolutions, and fused NVFP4/MXFP8 MoE in 17.6 GiB (~1.72s at 32k tokens with 49-stream capture).

``VLLMLoopedSource`` wraps an in-process vLLM ``LLM`` instance (``VLLM_ENABLE_V1_MULTIPROCESSING=0``,
``enforce_eager=True`` or chunk sizes above CUDA graph capture) and hooks ``Inkling2LoopModel``'s
``forward`` and ``_run_layer`` to copy each visit's output ``stack[num_blocks]`` asynchronously
into a reused pinned host buffer, exposing the exact ``LoopedSource`` interface expected by
``models.source_rows_host`` and ``api.SpeculativeEncoder``.
"""

from __future__ import annotations

import contextlib
from typing import Sequence

import torch

from speculative_encoding.serving.vllm_writer import vllm_decoder, vllm_model
from speculative_encoding.translator.model import SourceGeometry


def vllm_visit_layers(decoder) -> list[int]:
    """The physical layer index of every visit of a vLLM ``Inkling2LoopModel``, in call order."""

    core = getattr(decoder, "loop_core", None)
    config = getattr(decoder, "config", None)
    num_layers = len(decoder.layers)
    if core is None:
        if config is None:
            raise ValueError(f"{type(decoder).__name__}: missing loop_core and config")
        start = int(config.loop_layer_index_start)
        end = int(config.loop_layer_index_end)
        passes = int(config.loop_num_passes)
    else:
        start, end = int(core.start), int(core.stop)
        passes = int(getattr(config, "num_loop_passes",
                             getattr(config, "loop_num_passes", 1)))
    if passes <= 1:
        raise ValueError(f"{type(decoder).__name__} is not a looped model (passes={passes})")
    return [*range(start), *(list(range(start, end)) * passes), *range(end, num_layers)]


class _VLLMModelHandle:
    """Thin proxy so ``SpeculativeEncoder``'s ``source.model.to(device)`` does not relocate or
    disturb a vLLM engine's quantized weights."""

    def __init__(self, module: torch.nn.Module, decoder: torch.nn.Module):
        self._module = module
        self._decoder = decoder

    def to(self, device=None, *args, **kwargs):
        if device is not None:
            target = torch.device(device)
            cur = self.device
            if target.type != cur.type or (target.index is not None and cur.index is not None
                                           and target.index != cur.index):
                raise RuntimeError(
                    f"VLLMLoopedSource cannot be moved from {cur} to {target}")
        return self

    @property
    def device(self) -> torch.device:
        for mod in (self._decoder, self._module):
            params = getattr(mod, "parameters", None)
            if callable(params):
                for param in params():
                    return param.device
        return torch.device("cpu")

    def parameters(self, recurse: bool = True):
        params = getattr(self._module, "parameters", None)
        if callable(params):
            return params(recurse=recurse)
        return self._decoder.parameters(recurse=recurse)

    def __getattr__(self, name: str):
        return getattr(self._module, name)


class VLLMLoopedSource:
    """Drop-in ``LoopedSource`` backed by an in-process vLLM ``Inkling2LoopModel``.

    Exposes ``source_rows_host(header_ids, doc_ids, device)`` and ``read_hidden_states(ids)``
    plus ``generate_and_capture(prompt_ids, sampling_params)`` for capturing all 49 streams
    during a live agent generation pass.
    """

    is_source_only = True

    def __init__(self, llm, name: str = "inkling2-mini", *, use_normed_embed: bool = True,
                 embed_chunk: int = 16384):
        self.llm = llm
        self.name = name
        self.use_normed_embed = bool(use_normed_embed)
        self.embed_chunk = max(1, int(embed_chunk))
        self._raw_model = vllm_model(llm)
        self.decoder = vllm_decoder(llm)
        self.model = _VLLMModelHandle(self._raw_model, self.decoder)
        self.layers = self.decoder.layers
        self.config = getattr(self.decoder, "config", None)
        self.visits = vllm_visit_layers(self.decoder)
        if not hasattr(self.decoder, "_run_layer"):
            raise RuntimeError(
                f"{self.name}: expected Inkling2LoopModel with _run_layer, "
                f"got {type(self.decoder).__name__}")
        self.kv_layers, self.cache_layers = (), 0
        self.all_full_attention = False
        self.layer_types = tuple(getattr(self.config, "layer_types", ()))

        self._capture: dict | None = None
        self._orig_forward = self.decoder.forward
        self._orig_run_layer = self.decoder._run_layer
        self._installed = False
        self._install_hooks()

    # -- properties & geometry ---------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.decoder.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def width(self) -> int:
        if self.config is not None and hasattr(self.config, "hidden_size"):
            return int(self.config.hidden_size)
        return int(self.decoder.embed_tokens.weight.shape[-1])

    def source_geometry(self) -> SourceGeometry:
        return SourceGeometry(1 + len(self.visits), self.width)

    def target_geometry(self):
        raise NotImplementedError(f"{self.name}: looped vLLM source has no target geometry")

    # -- hook lifecycle ----------------------------------------------------------------------
    def _install_hooks(self) -> None:
        if self._installed:
            return
        orig_forward = self._orig_forward
        orig_run_layer = self._orig_run_layer
        expected_visits = len(self.visits)

        def wrapped_forward(positions: torch.Tensor, inputs_embeds: torch.Tensor):
            state = self._capture
            if state is not None:
                tokens = int(positions.shape[0])
                p0 = int(positions[0].item())
                p_last = int(positions[-1].item())
                if p_last != p0 + tokens - 1:
                    raise RuntimeError(
                        f"{self.name}: non-contiguous positions [{p0}..{p_last}] "
                        f"(len={tokens}); capture requires single-sequence prefill")
                state["p0"] = p0
                state["tokens"] = tokens
                state["visit"] = 0
                in_prompt = p0 < state["total"]
                state["active_chunk"] = in_prompt
                if in_prompt:
                    take = min(tokens, state["total"] - p0)
                    state["take"] = take
                    state["seen"] += take
            out = orig_forward(positions, inputs_embeds)
            if state is not None and state.get("active_chunk"):
                if state["visit"] != expected_visits:
                    raise RuntimeError(
                        f"{self.name}: captured {state['visit']} layer visits, "
                        f"expected {expected_visits}")
            return out

        def wrapped_run_layer(i, pass_idx, stack, num_blocks, *args, **kwargs):
            new_num_blocks, outputs = orig_run_layer(
                i, pass_idx, stack, num_blocks, *args, **kwargs)
            state = self._capture
            if state is not None and state.get("active_chunk"):
                visit = state["visit"]
                state["visit"] = visit + 1
                p0 = state["p0"]
                take = state["take"]
                src = stack[new_num_blocks][:take]
                if src.dtype != state["dtype"]:
                    src = src.to(state["dtype"])
                state["buf"][1 + visit, p0:p0 + take].copy_(src, non_blocking=True)
            return new_num_blocks, outputs

        self.decoder.forward = wrapped_forward
        self.decoder._run_layer = wrapped_run_layer
        self._installed = True

    def close(self) -> None:
        """Restore the wrapped vLLM decoder methods."""

        if self._installed:
            self.decoder.forward = self._orig_forward
            self.decoder._run_layer = self._orig_run_layer
            self._installed = False
            self._capture = None

    # -- stream 0 + capture ------------------------------------------------------------------
    @torch.no_grad()
    def _write_embed_stream(self, ids: list[int], dest: torch.Tensor) -> None:
        """Populate stream 0 (``[total, width]``) from vLLM's own ``embed_tokens`` +
        ``embed_norm``, chunked to bound transient GPU memory."""

        device = self.device
        total = len(ids)
        has_norm = self.use_normed_embed and hasattr(self.decoder, "embed_norm")
        for start in range(0, total, self.embed_chunk):
            end = min(total, start + self.embed_chunk)
            chunk_ids = torch.tensor(ids[start:end], device=device, dtype=torch.long)
            emb = self.decoder.embed_tokens(chunk_ids)
            if has_norm:
                emb = self.decoder.embed_norm(emb)
            dest[start:end].copy_(emb.to(dest.dtype), non_blocking=True)

    @contextlib.contextmanager
    def _capture_into(self, ids: list[int], host: torch.Tensor):
        total = len(ids)
        self._write_embed_stream(ids, host[0])
        state = {
            "buf": host,
            "total": total,
            "dtype": host.dtype,
            "p0": 0,
            "tokens": 0,
            "take": 0,
            "visit": 0,
            "seen": 0,
            "active_chunk": False,
        }
        self._capture = state
        try:
            yield state
        finally:
            self._capture = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if state["seen"] != total:
            raise RuntimeError(
                f"{self.name}: captured {state['seen']} prompt tokens, expected {total} "
                f"(is enable_prefix_caching=True or CUDA graph capture active for this length?)")

    def _alloc_host(self, total: int, pin: bool) -> torch.Tensor:
        from speculative_encoding.models import pinned

        streams = 1 + len(self.visits)
        count = streams * total * self.width
        return pinned("rows", count, self.dtype, pin)[:count].view(streams, total, self.width)

    @torch.no_grad()
    def generate_and_capture(self, prompt_ids: Sequence[int], sampling_params=None, *,
                             header_tokens: int = 0, device="cuda"):
        """Run ``self.llm.generate`` on ``prompt_ids`` while capturing all 49 prompt streams into
        a ``HostRows`` (decode steps beyond ``len(prompt_ids)`` are ignored).

        Returns ``(outputs, HostRows)``."""

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from speculative_encoding.models import HostRows

        ids = [int(t) for t in prompt_ids]
        target_device = torch.device(device)
        host = self._alloc_host(len(ids), pin=target_device.type == "cuda")
        params = sampling_params if sampling_params is not None else SamplingParams(
            temperature=0.0, max_tokens=1)
        with self._capture_into(ids, host):
            outputs = self.llm.generate(
                [TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)
        return outputs, HostRows(host, int(header_tokens), target_device)

    @torch.no_grad()
    def source_rows_host(self, header_ids, doc_ids, device):
        """``LoopedSource.source_rows_host`` drop-in: prefill ``header_ids + doc_ids`` in vLLM
        and return ``HostRows`` with the header dropped."""

        header = [int(t) for t in header_ids]
        doc = [int(t) for t in doc_ids]
        _, rows = self.generate_and_capture(header + doc, header_tokens=len(header), device=device)
        return rows

    @torch.no_grad()
    def read_hidden_states(self, ids) -> torch.Tensor:
        """Source streams ``[tokens, 1 + visits, width]`` on ``self.device``."""

        if torch.is_tensor(ids):
            id_list = [int(t) for t in ids.reshape(-1).tolist()]
        else:
            id_list = [int(t) for t in ids]
        rows = self.source_rows_host([], id_list, self.device)
        return rows[:].to(self.device)

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        *,
        name: str = "inkling2-mini",
        max_model_len: int = 40960,
        gpu_memory_utilization: float = 0.70,
        enforce_eager: bool = True,
        enable_prefix_caching: bool = False,
        seed: int = 0,
        **llm_kwargs,
    ) -> "VLLMLoopedSource":
        """Create a vLLM ``LLM`` for Inkling 2 Mini and wrap it as a ``VLLMLoopedSource``."""

        from vllm import LLM

        llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            language_model_only=True,
            enable_prefix_caching=enable_prefix_caching,
            enforce_eager=enforce_eager,
            seed=seed,
            **llm_kwargs,
        )
        return cls(llm, name=name)


__all__ = ["VLLMLoopedSource", "vllm_visit_layers"]
