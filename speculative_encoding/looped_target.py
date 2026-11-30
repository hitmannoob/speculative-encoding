"""Looped decoders (Inkling 2 Mini) as translator targets: writing their cache from predicted
attention inputs.

A looped model's cache is not one K/V pair per layer module. Inkling 2 Mini runs layers 6-17
three times per token, and every run (a *visit*) keeps its own cache layer: 48 visits, cache
layers ``layer_idx + cache_offset``. Each visit's attention takes separate key and value inputs
(the full-attention layers mix them from the finished blocks with separate queries; the loop's
later passes gate them with messages from the previous pass), and turns them into keys and
values with its own projection, short convolution and normalization. So a target stream here
is one visit's key input or value input, already normalized as the attention module receives
it: ``2 * visits`` streams per token (96 for Inkling 2 Mini), in call order, keys first.

``LoopedTarget.write_prefix`` runs the decoder as a cache writer over the document: every
visit's key and value inputs are replaced by the given streams, attention only stores K/V (and
the key/value convolution states, which the model's own code updates), and the mixture of
experts is skipped. The convolutions after attention and after the expert block then hold
zeros for the document's last tokens; ``tail`` re-reads the last few document tokens natively
on top of the written cache so those states come from real activations.
``target_check`` measures what this costs on the model's own inputs.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy

import torch

from speculative_encoding.looped import LoopedSource, visit_layers
from speculative_encoding.translator.model import TargetGeometry

_CACHE_ONLY = "looped_target_cache_only"
_REGISTERED = False
_CAPTURE: contextvars.ContextVar["dict | None"] = contextvars.ContextVar(
    "looped_target_capture", default=None)


def _cache_only_attention(module, query, key, value, attention_mask, **kwargs):
    """Store nothing extra, return zeros shaped like eager attention's output. The block and
    message attentions (which mix finished blocks, not tokens) also come here and return
    zeros: in the writer their outputs only feed inputs that are replaced."""

    capture = _CAPTURE.get()
    if capture is not None and getattr(module, "_looped_visit", None) is not None:
        visit = module._looped_visit
        tokens = capture["tokens"]
        capture["kv"][visit] = (key[..., -tokens:, :], value[..., -tokens:, :])
    shape = (query.shape[0], query.shape[2], query.shape[1], value.shape[-1])
    return query.new_zeros(*shape), None


class LoopedTarget(LoopedSource):
    """A looped model as a target: its target streams, cache writer and self-check. Also a
    source (``LoopedSource``)."""

    is_source_only = False

    def __init__(self, model: torch.nn.Module, name: str | None = None, *, check: bool = True,
                 tail: int = 0):
        super().__init__(model, name, check=check)  # the source streams' check
        self.tail = int(tail)
        self.attentions = [layer.self_attn for layer in self.layers]
        self.target_report = None
        if check:
            self.target_check()

    # -- geometry ---------------------------------------------------------------------------
    @property
    def target_streams(self) -> int:
        return 2 * len(self.visits)

    def target_geometry(self) -> TargetGeometry:
        return TargetGeometry(self.target_streams, self.width)

    def logits(self, hidden):
        logits = self.model.get_output_embeddings()(hidden)
        cap = getattr(self.config, "final_logit_softcapping", None)
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def new_cache(self):
        from transformers import DynamicCache

        return DynamicCache(config=self.config)

    # -- hooks ------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _visits(self, on_attention):
        """Number every attention call of one forward by visit (call order) and pass
        ``(visit, module, args, kwargs)`` to ``on_attention`` (a pre-hook that may return new
        ``(args, kwargs)``)."""

        state = {"visit": 0}

        def reset(module, args, kwargs):
            state["visit"] = 0

        def pre(module, args, kwargs):
            visit = state["visit"] % len(self.visits)
            state["visit"] += 1
            module._looped_visit = visit
            return on_attention(visit, module, args, kwargs)

        hooks = [self.decoder.register_forward_pre_hook(reset, with_kwargs=True)]
        hooks += [attention.register_forward_pre_hook(pre, with_kwargs=True)
                  for attention in self.attentions]
        try:
            yield state
        finally:
            for hook in hooks:
                hook.remove()
            for attention in self.attentions:
                attention._looped_visit = None

    @torch.no_grad()
    def attention_inputs(self, ids, cache=None) -> torch.Tensor:
        """The model's own target streams for ``ids``: ``[tokens, 2 * visits, width]``, each
        visit's key input then its value input, as the attention module receives them.
        ``cache``: run with it (filling it), so the streams and that cache come from one
        forward."""

        ids = ids.reshape(1, -1).to(self.device)
        out = torch.empty((ids.shape[1], self.target_streams, self.width), dtype=self.dtype,
                          device=self.device)

        def record(visit, module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            key = kwargs.get("key_hidden_states")
            value = kwargs.get("value_hidden_states")
            out[:, 2 * visit] = (hidden if key is None else key)[0]
            out[:, 2 * visit + 1] = (hidden if value is None else value)[0]
            return None

        with self._visits(record):
            if cache is None:
                self.decoder(input_ids=ids, use_cache=False)
            else:
                self.decoder(input_ids=ids, cache=cache, use_cache=True)
        return out

    # -- the cache writer -------------------------------------------------------------------
    @contextlib.contextmanager
    def _substitute(self, streams, capture):
        global _REGISTERED
        if not _REGISTERED:
            from transformers import AttentionInterface

            AttentionInterface.register(_CACHE_ONLY, _cache_only_attention)
            _REGISTERED = True

        def replace(visit, module, args, kwargs):
            kwargs = dict(kwargs)
            kwargs["key_hidden_states"] = streams[:, 2 * visit].unsqueeze(0).to(self.dtype)
            kwargs["value_hidden_states"] = streams[:, 2 * visit + 1].unsqueeze(0).to(self.dtype)
            return args, kwargs

        skipped = []
        for layer in self.layers:
            original = layer.mlp.forward
            layer.mlp.forward = lambda hidden_states, *a, **k: torch.zeros_like(hidden_states)
            skipped.append((layer.mlp, original))
        previous = getattr(self.config, "_attn_implementation_internal", None)
        self.config._attn_implementation_internal = _CACHE_ONLY
        token = _CAPTURE.set(capture)
        try:
            with self._visits(replace):
                yield
        finally:
            _CAPTURE.reset(token)
            self.config._attn_implementation_internal = previous
            for module, original in skipped:
                module.forward = original

    def write_prefix(self, ids, streams, header_cache, positions, *, capture=False, tail=None):
        """Extend ``header_cache`` with a document whose target streams are ``streams``
        ``[tokens, 2 * visits, width]``; ``ids`` are its real token ids. ``tail``: re-read
        the last ``tail`` document tokens natively on top (default ``self.tail``). Returns
        ``(cache, captured)``: ``captured[visit] = (keys, values)`` of the written tokens.
        ``target_check`` measures the writer on the model's own streams."""

        tail = self.tail if tail is None else int(tail)
        ids = ids.reshape(-1).to(self.device)
        tokens = int(ids.numel())
        if streams.shape != (tokens, self.target_streams, self.width):
            raise ValueError(f"{self.name}: streams must be "
                             f"[{tokens}, {self.target_streams}, {self.width}]")
        written = tokens - min(tail, tokens - 1)
        cache = copy.deepcopy(header_cache)
        positions = positions.reshape(-1).to(self.device)
        captured = {}
        # In chunks of ``self.chunk`` tokens: Inkling's attention builds its relative-position
        # bias ([heads, queries, keys]) before the attention function, 25 GB per visit for one
        # 16k-token call.
        for first in range(0, written, self.chunk):
            last = min(written, first + self.chunk)
            record = {"tokens": last - first, "kv": {}} if capture else None
            with self._substitute(streams[first:last], record):
                self.decoder(input_ids=ids[first:last].view(1, -1),
                             position_ids=positions[first:last].view(1, -1), cache=cache,
                             use_cache=True)
            for visit, (keys, values) in (record["kv"].items() if capture else ()):
                if visit in captured:
                    keys = torch.cat((captured[visit][0], keys), dim=-2)
                    values = torch.cat((captured[visit][1], values), dim=-2)
                captured[visit] = (keys, values)
        if written < tokens:
            self.decoder(input_ids=ids[written:].view(1, -1),
                         position_ids=positions[written:].view(1, -1), cache=cache,
                         use_cache=True)
        return cache, (captured if capture else None)

    @torch.no_grad()
    def native_prefix(self, ids, positions=None):
        """The native cache of ``ids``, read in chunks of ``self.chunk`` tokens (eager
        attention materializes a [heads, tokens, keys] score tensor per visit)."""

        cache = self.new_cache()
        ids = ids.reshape(-1).to(self.device)
        if positions is None:
            positions = torch.arange(ids.numel(), device=self.device)
        for first in range(0, ids.numel(), self.chunk):
            last = min(ids.numel(), first + self.chunk)
            self.decoder(input_ids=ids[first:last].view(1, -1),
                         position_ids=positions[first:last].reshape(1, -1).to(self.device),
                         cache=cache, use_cache=True)
        return cache

    @torch.no_grad()
    def hidden(self, ids):
        """Final hidden states of a native read of ``ids`` (chunked, as ``native_prefix``)."""

        cache = self.new_cache()
        ids = ids.reshape(-1).to(self.device)
        out = []
        for first in range(0, ids.numel(), self.chunk):
            last = min(ids.numel(), first + self.chunk)
            out.append(self.forward(ids[first:last], torch.arange(first, last,
                                                                  device=self.device), cache))
        return torch.cat(out)

    @torch.no_grad()
    def greedy(self, cache, ids, position, *, max_new_tokens, eos_token_ids=()):
        """Greedy decoding after ``cache`` (consumed): read ``ids`` from ``position``, then
        generate up to ``max_new_tokens``."""

        ids = ids.reshape(-1).to(self.device)
        hidden = self.forward(ids, torch.arange(position, position + ids.numel(),
                                                device=self.device), cache)[-1]
        position += int(ids.numel())
        stop, tokens = {int(t) for t in eos_token_ids}, []
        while len(tokens) < max_new_tokens:
            token = int(self.logits(hidden).argmax(-1))
            tokens.append(token)
            if token in stop:
                break
            hidden = self.forward(torch.tensor([token], device=self.device),
                                  torch.tensor([position], device=self.device), cache)[-1]
            position += 1
        return tokens

    def forward(self, ids, positions, cache):
        output = self.decoder(input_ids=ids.reshape(1, -1).to(self.device),
                              position_ids=positions.reshape(1, -1).to(self.device),
                              cache=cache, use_cache=True)
        return output.last_hidden_state[0]

    # -- self check -------------------------------------------------------------------------
    @torch.no_grad()
    def target_check(self, tokens: int = 12, header: int = 3, continuation: int = 5,
                     tails=(0, 4)):
        """Write the document from the model's *own* target streams, captured in the same
        forward that builds the native cache, then compare (a) every visit's written keys and
        values with that cache's (exact up to recomputation noise) and (b) the
        continuation's logits with the native continuation's (what the reset convolution
        states cost, per ``tail``). ``noise`` is the same comparison between the native
        cache and a native cache built in two pieces (header, then document): the
        recomputation floor of this dtype."""

        def relative(actual, expected):
            expected = expected.float()
            return float((actual.float() - expected).norm() / expected.norm().clamp_min(1e-6))

        layers = visit_layers(self.config)
        ids = self.probe_ids(header + tokens + continuation)
        doc = ids[header:header + tokens]
        native = self.new_cache()
        streams = self.attention_inputs(ids[:header + tokens], cache=native)[header:]
        cont_positions = torch.arange(header + tokens, ids.numel(), device=self.device)
        expected = self.logits(self.forward(ids[header + tokens:], cont_positions,
                                            copy.deepcopy(native)))

        def kv_errors(cache, written):
            errors = []
            for visit, layer in enumerate(layers):
                got = cache.layers[layer + self._cache_offset(visit)]
                want = native.layers[layer + self._cache_offset(visit)]
                span = slice(header, header + written)
                errors.append(max(relative(got.keys[0, :, span], want.keys[0, :, span]),
                                  relative(got.values[0, :, span], want.values[0, :, span])))
            return errors

        split = self.native_prefix(ids[:header])
        self.forward(doc, torch.arange(header, header + tokens, device=self.device), split)
        noise = kv_errors(split, tokens)
        report = {"visits": len(self.visits), "streams": self.target_streams,
                  "noise": {"kv_max": max(noise), "kv_mean": sum(noise) / len(noise)},
                  "tails": {}}
        positions = torch.arange(header, header + tokens, device=self.device)
        for tail in tails:
            cache, captured = self.write_prefix(doc, streams, self.native_prefix(ids[:header]),
                                                positions, capture=True, tail=tail)
            written = tokens - min(tail, tokens - 1)
            errors = kv_errors(cache, written)
            worst = max(range(len(errors)), key=errors.__getitem__)
            got = self.logits(self.forward(ids[header + tokens:], cont_positions, cache))
            report["tails"][tail] = {
                "kv_max": errors[worst], "kv_mean": sum(errors) / len(errors),
                "worst_visit": f"{worst} (layer {layers[worst]})",
                "visits_captured": len(captured),
                "continuation_logits": relative(got, expected),
                "same_argmax": float((got.argmax(-1) == expected.argmax(-1)).float().mean())}
        self.target_report = report
        return report

    def _cache_offset(self, visit: int) -> int:
        """Cache layer of ``visit`` minus its layer index: 0 outside the loop and on the
        first pass; later passes use the copies appended after the model's own layers."""

        start = int(self.config.loop_layer_index_start)
        loop = int(self.config.loop_layer_index_end) - start
        passes = int(self.config.loop_num_passes)
        if not start <= visit < start + loop * passes:
            return 0
        run = (visit - start) // loop
        return 0 if run == 0 else int(self.config.num_hidden_layers) + (run - 1) * loop - start


__all__ = ["LoopedTarget"]
