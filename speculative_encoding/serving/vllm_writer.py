"""vLLM-native K/V-only cache writer for in-process cross-model translation.

Instead of hosting a second Hugging Face copy of the receiver model on the GPU and running its full
decoder forward (``ModelInterface.write_prefix``, which computes and discards ``q_proj``,
``o_proj`` and clones the cache on every chunk), ``VLLMCacheWriter`` reads the receiver's own
already-loaded vLLM weights:

* ``embed_tokens`` for ``prompts.document_tensors``;
* ``input_layernorm``, the K/V slice of ``qkv_proj`` (skipping Q and O), optional ``k_norm``
  (Qwen 3), and ``rotary_emb.cos_sin_cache`` (including YaRN scaling) to turn translator decoder
  states directly into ``[layers, 2, header + document, kv_heads, head_dim]`` on the GPU.

Header K/V (typically 10-30 tokens, constant for every document of a role) are captured once from
vLLM itself via ``TranslatedKVConnector``'s ``capture`` path.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import torch
import torch.nn.functional as F

from speculative_encoding import settings

_CAPTURE_COUNTER = itertools.count()


def vllm_model(llm):
    """Return the underlying in-process ``nn.Module`` held by a vLLM v1 ``LLM`` instance
    (requires ``VLLM_ENABLE_V1_MULTIPROCESSING=0``)."""

    engine = llm.llm_engine
    core = getattr(engine, "engine_core", None)
    if core is None:
        raise RuntimeError("cannot find engine_core on vllm.LLM (is vLLM v1 enabled?)")
    inner = getattr(core, "engine_core", core)
    executor = getattr(inner, "model_executor", None)
    if executor is None:
        raise RuntimeError(
            "cannot access in-process model_executor (set VLLM_ENABLE_V1_MULTIPROCESSING=0)")
    driver = getattr(executor, "driver_worker", executor)
    worker = getattr(driver, "worker", driver)
    return worker.model_runner.model


def vllm_decoder(llm):
    """Unwrap a vLLM model (including ``CUDAGraphWrapper`` and VLM wrappers such as Pixtral) to
    the text decoder exposing ``embed_tokens`` and ``layers``."""

    module = vllm_model(llm)
    for _ in range(6):
        if hasattr(module, "embed_tokens") and hasattr(module, "layers"):
            return module
        if hasattr(module, "language_model"):
            module = module.language_model
        elif hasattr(module, "model"):
            module = module.model
        elif hasattr(module, "runnable"):
            module = module.runnable
        else:
            break
    raise RuntimeError(f"cannot find text decoder (embed_tokens + layers) inside {type(module)}")


def capture_header_kv(llm, header_ids: Sequence[int], *, salt: str | None = None) -> torch.Tensor:
    """Run one tiny vLLM forward over ``header_ids`` with ``TranslatedKVConnector``'s ``capture``
    hook and return the captured K/V tensor ``[layers, 2, len(header_ids), kv_heads, head_dim]``
    on the GPU. Must be called from the main thread (not inside a ``generate`` call)."""

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from speculative_encoding.serving import vllm_connector as VC

    ids = [int(t) for t in header_ids]
    if not ids:
        raise ValueError("header_ids must be non-empty")
    tag = f"__vllm_writer_hdr_{next(_CAPTURE_COUNTER)}"
    prompt = TokensPrompt(prompt_token_ids=ids, cache_salt=salt or tag)
    params = SamplingParams(
        temperature=0.0, max_tokens=1,
        extra_args={"kv_transfer_params": {"capture": tag}})
    llm.generate([prompt], [params], use_tqdm=False)
    captured = VC.STORE.pop(tag)
    assert captured["tokens"] == len(ids), (captured["tokens"], len(ids))
    layers = sorted(captured["kv"])
    return torch.stack([captured["kv"][layer] for layer in layers], dim=0).contiguous()


def _rmsnorm_eps(module) -> float:
    for attr in ("variance_epsilon", "eps"):
        val = getattr(module, attr, None)
        if val is not None:
            return float(val)
    return 1e-6


def _apply_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Batched RMSNorm matching vLLM/HF: fp32 variance, cast to input dtype, multiply by weight."""

    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(x.dtype)


def _extract_kv_weights(attn):
    """Return ``(kv_weight [2*kv_size, H], kv_bias [2*kv_size] | None, kv_heads, head_dim)`` from
    a vLLM attention module (fused ``qkv_proj``) or an HF-style attention module (``k_proj`` +
    ``v_proj``)."""

    head_dim = int(attn.head_dim)
    if hasattr(attn, "qkv_proj"):
        qkv = attn.qkv_proj
        sizes = getattr(qkv, "output_sizes", None)
        if sizes is not None and len(sizes) == 3:
            q_size, k_size, v_size = (int(s) for s in sizes)
        else:
            q_size = int(attn.q_size)
            k_size = v_size = int(attn.kv_size)
        assert k_size == v_size and k_size % head_dim == 0, (q_size, k_size, v_size, head_dim)
        kv_weight = qkv.weight[q_size : q_size + k_size + v_size]
        bias = getattr(qkv, "bias", None)
        kv_bias = None if bias is None else bias[q_size : q_size + k_size + v_size]
        return kv_weight, kv_bias, k_size // head_dim, head_dim
    # Separate k_proj / v_proj (e.g. HF models in tests).
    k_w, v_w = attn.k_proj.weight, attn.v_proj.weight
    assert k_w.shape == v_w.shape and k_w.shape[0] % head_dim == 0
    kv_weight = torch.cat((k_w, v_w), dim=0)
    k_b, v_b = getattr(attn.k_proj, "bias", None), getattr(attn.v_proj, "bias", None)
    kv_bias = None if (k_b is None and v_b is None) else torch.cat((k_b, v_b), dim=0)
    return kv_weight, kv_bias, k_w.shape[0] // head_dim, head_dim


def _apply_rope_keys(
    keys: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
    rotary_dim: int, is_neox_style: bool,
) -> torch.Tensor:
    """Apply vLLM's precomputed ``cos_sin_cache`` (``[max_pos, rotary_dim]``) to keys of shape
    ``[..., tokens, kv_heads, head_dim]``."""

    cos_sin = cos_sin_cache.index_select(0, positions.to(cos_sin_cache.device))
    cos, sin = cos_sin.chunk(2, dim=-1)  # [T, rotary_dim // 2]
    # Broadcast over leading dims (e.g. [L]) and kv_heads: [..., T, 1, rotary_dim // 2]
    view_shape = (1,) * (keys.ndim - 3) + (positions.numel(), 1, rotary_dim // 2)
    cos = cos.view(view_shape)
    sin = sin.view(view_shape)

    k_rot = keys[..., :rotary_dim]
    orig_dtype = k_rot.dtype
    k_f = k_rot.to(cos.dtype)
    if is_neox_style:
        x1, x2 = k_f.chunk(2, dim=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        rotated = torch.cat((o1, o2), dim=-1).to(orig_dtype)
    else:
        x1, x2 = k_f[..., ::2], k_f[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        rotated = torch.stack((o1, o2), dim=-1).flatten(-2).to(orig_dtype)

    if rotary_dim == keys.shape[-1]:
        return rotated
    return torch.cat((rotated, keys[..., rotary_dim:]), dim=-1)


class VLLMCacheWriter:
    """Project translator decoder states directly into vLLM K/V prefixes using vLLM's own
    already-loaded receiver weights (no Hugging Face receiver copy, no Q/O projections).

    Works for any full-attention decoder whose layers expose ``input_layernorm``, ``self_attn``
    (with ``qkv_proj`` or ``k_proj``/``v_proj``, optional ``k_norm``, and ``rotary_emb`` with
    ``cos_sin_cache``): Llama 3.1, Ministral 3, Qwen 3, Phi-4, etc.
    """

    def __init__(self, decoder, head=None, *, chunk: int = 4096):
        self.decoder = decoder
        self.embed_tokens = decoder.embed_tokens
        self.chunk = int(chunk)
        layers = list(decoder.layers)
        if not layers:
            raise ValueError("decoder has no layers")
        self.num_layers = len(layers)

        first_param = next(layers[0].parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype

        # Pre-stack per-layer input norms, K/V projection weights (K+V slice only), optional K
        # norms, and check whether every layer shares one RoPE cache.
        in_norm_w, kv_w_list, kv_b_list, k_norm_w = [], [], [], []
        in_eps_set, k_eps_set = set(), set()
        kv_heads_set, head_dim_set = set(), set()
        ropes = []

        for layer in layers:
            norm = layer.input_layernorm
            in_norm_w.append(norm.weight.detach())
            in_eps_set.add(_rmsnorm_eps(norm))

            attn = layer.self_attn
            kv_w, kv_b, kv_heads, head_dim = _extract_kv_weights(attn)
            kv_w_list.append(kv_w.detach())
            if kv_b is not None:
                kv_b_list.append(kv_b.detach())
            kv_heads_set.add(kv_heads)
            head_dim_set.add(head_dim)

            kn = getattr(attn, "k_norm", None)
            if kn is not None:
                k_norm_w.append(kn.weight.detach())
                k_eps_set.add(_rmsnorm_eps(kn))

            rope = getattr(attn, "rotary_emb", None)
            if rope is None:
                rope = getattr(decoder, "rotary_emb", None)
            if rope is None:
                raise RuntimeError("cannot find rotary_emb on attention layer or decoder")
            ropes.append(rope)

        assert len(in_eps_set) == 1, f"mixed input_layernorm eps: {in_eps_set}"
        assert len(kv_heads_set) == 1 and len(head_dim_set) == 1, (kv_heads_set, head_dim_set)
        assert not k_norm_w or len(k_norm_w) == self.num_layers
        assert not kv_b_list or len(kv_b_list) == self.num_layers

        self.kv_heads = kv_heads_set.pop()
        self.head_dim = head_dim_set.pop()
        self.kv_size = self.kv_heads * self.head_dim
        self.width = int(in_norm_w[0].shape[0])
        self.in_norm_eps = in_eps_set.pop()

        # Stacked weights for batched matmul across all L layers:
        #   in_norm_weight: [L, 1, H]
        #   kv_weight_t:    [L, H, 2 * kv_size]
        self.in_norm_weight = torch.stack(in_norm_w, dim=0).unsqueeze(1).contiguous()
        self.kv_weight_t = torch.stack(kv_w_list, dim=0).transpose(1, 2).contiguous()
        self.kv_bias = (
            torch.stack(kv_b_list, dim=0).unsqueeze(1).contiguous() if kv_b_list else None)
        self.k_norm_weight = (
            torch.stack(k_norm_w, dim=0).view(self.num_layers, 1, 1, self.head_dim).contiguous()
            if k_norm_w else None)
        self.k_norm_eps = k_eps_set.pop() if k_eps_set else 1e-6

        # RoPE: vLLM stores precomputed cos_sin_cache on rotary_emb.
        self._ropes = ropes
        first_rope = ropes[0]
        self._shared_rope = all(
            getattr(r, "cos_sin_cache", None) is getattr(first_rope, "cos_sin_cache", None)
            and getattr(r, "rotary_dim", None) == getattr(first_rope, "rotary_dim", None)
            and getattr(r, "is_neox_style", True) == getattr(first_rope, "is_neox_style", True)
            for r in ropes)
        if not hasattr(first_rope, "cos_sin_cache"):
            raise RuntimeError(
                f"rotary_emb ({type(first_rope).__name__}) has no cos_sin_cache")

        # Optional pre-stacked UnifiedHead weights (avoids re-stacking on every chunk).
        self.head = None
        if head is not None:
            self.bind_head(head)

        # Cached header K/V tensors keyed by tuple(header_ids).
        self._headers: dict[tuple[int, ...], torch.Tensor] = {}

    @classmethod
    def from_llm(cls, llm, head=None, *, chunk: int = 4096) -> "VLLMCacheWriter":
        return cls(vllm_decoder(llm), head=head, chunk=chunk)

    def bind_head(self, head) -> None:
        """Pre-stack a translator ``UnifiedHead``'s per-layer norms and projection matrices so
        ``write_document`` never allocates/re-stacks weights per call."""

        self.head = head
        self.depth_readout = (
            head.depth_readout.detach().to(self.device, self.dtype)
            if head.depth_readout is not None else None)
        self.head_norm_eps = float(head.norms[0].eps)
        self.head_norm_weight = torch.stack(
            [norm.weight.detach() for norm in head.norms], dim=0).to(
                self.device, self.dtype).unsqueeze(1).contiguous()
        self.head_weight_t = torch.stack(
            [mapping.weight.detach() for mapping in head.maps], dim=0).to(
                self.device, self.dtype).transpose(1, 2).contiguous()
        if head.maps[0].bias is not None:
            self.head_bias = torch.stack(
                [mapping.bias.detach() for mapping in head.maps], dim=0).to(
                    self.device, self.dtype).unsqueeze(1).contiguous()
        else:
            self.head_bias = None

    @torch.no_grad()
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings from vLLM's own ``embed_tokens`` (used by ``prompts.document_tensors``)."""

        return self.embed_tokens(ids.to(self.device))

    def cache_header(self, llm, header_ids: Sequence[int]) -> torch.Tensor:
        """Capture and cache native K/V for ``header_ids`` via vLLM (call on the main thread)."""

        key = tuple(int(t) for t in header_ids)
        cached = self._headers.get(key)
        if cached is None:
            cached = capture_header_kv(llm, key).to(device=self.device, dtype=self.dtype)
            self._headers[key] = cached
        return cached

    def get_header(self, header_ids: Sequence[int]) -> torch.Tensor:
        key = tuple(int(t) for t in header_ids)
        if key not in self._headers:
            raise KeyError(
                f"header of length {len(key)} not cached; call writer.cache_header(llm, header_ids) "
                "on the main thread before serving")
        return self._headers[key]

    @torch.no_grad()
    def _hidden_chunk_to_kv(
        self, hidden_lch: torch.Tensor, positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``hidden_lch`` ``[L, c, H]`` -> post-RoPE ``(K, V)`` each ``[L, c, kv_heads, head_dim]``."""

        c = hidden_lch.shape[1]
        x = _apply_rms_norm(hidden_lch, self.in_norm_weight, self.in_norm_eps)
        if self.kv_bias is None:
            kv = torch.bmm(x, self.kv_weight_t)
        else:
            kv = torch.baddbmm(self.kv_bias, x, self.kv_weight_t)
        k, v = kv.split(self.kv_size, dim=-1)
        k = k.view(self.num_layers, c, self.kv_heads, self.head_dim)
        v = v.view(self.num_layers, c, self.kv_heads, self.head_dim)
        if self.k_norm_weight is not None:
            k = _apply_rms_norm(k, self.k_norm_weight, self.k_norm_eps)
        if self._shared_rope:
            rope = self._ropes[0]
            k = _apply_rope_keys(
                k, positions, rope.cos_sin_cache, int(rope.rotary_dim),
                bool(getattr(rope, "is_neox_style", True)))
        else:
            ks = []
            for layer_idx, rope in enumerate(self._ropes):
                ks.append(_apply_rope_keys(
                    k[layer_idx], positions, rope.cos_sin_cache, int(rope.rotary_dim),
                    bool(getattr(rope, "is_neox_style", True))))
            k = torch.stack(ks, dim=0)
        return k, v

    @torch.no_grad()
    def write_hidden(
        self, hidden: torch.Tensor, positions: torch.Tensor,
        header_kv: torch.Tensor | None = None, *, chunk: int | None = None,
    ) -> torch.Tensor:
        """Convert predicted layer inputs ``hidden`` ``[T, L, H]`` (with optional ``header_kv``
        ``[L, 2, H_len, kv_heads, head_dim]``) into ``[L, 2, H_len + T, kv_heads, head_dim]``."""

        tokens = int(hidden.shape[0])
        header_len = 0 if header_kv is None else int(header_kv.shape[2])
        step = self.chunk if chunk is None else int(chunk)
        prefix = torch.empty(
            (self.num_layers, 2, header_len + tokens, self.kv_heads, self.head_dim),
            dtype=self.dtype, device=self.device)
        if header_kv is not None:
            prefix[:, :, :header_len].copy_(header_kv)
        pos = positions.to(self.device)
        for first in range(0, tokens, step):
            last = min(tokens, first + step)
            h_lch = hidden[first:last].to(device=self.device, dtype=self.dtype).transpose(0, 1).contiguous()
            k, v = self._hidden_chunk_to_kv(h_lch, pos[first:last])
            prefix[:, 0, header_len + first : header_len + last].copy_(k)
            prefix[:, 1, header_len + first : header_len + last].copy_(v)
        return prefix

    @torch.no_grad()
    def write_document(
        self, states: torch.Tensor, positions: torch.Tensor,
        header_kv: torch.Tensor | None = None, *, chunk: int | None = None,
    ) -> torch.Tensor:
        """Fused ``UnifiedHead`` + target ``input_layernorm`` + K/V projection + optional
        ``k_norm`` + RoPE, chunked so the full ``[T, L, H]`` tensor is never materialized.

        ``states``: ``[T, streams, width]`` from ``encode.decode_states``.
        Returns ``[L, 2, header_len + T, kv_heads, head_dim]`` on ``self.device``.
        """

        if self.head is None:
            raise RuntimeError("call bind_head(head) before write_document")
        tokens = int(states.shape[0])
        header_len = 0 if header_kv is None else int(header_kv.shape[2])
        step = self.chunk if chunk is None else int(chunk)
        prefix = torch.empty(
            (self.num_layers, 2, header_len + tokens, self.kv_heads, self.head_dim),
            dtype=self.dtype, device=self.device)
        if header_kv is not None:
            prefix[:, :, :header_len].copy_(header_kv)
        pos = positions.to(self.device)
        with settings.autocast(self.device):
            for first in range(0, tokens, step):
                last = min(tokens, first + step)
                part = states[first:last].to(device=self.device, dtype=self.dtype)
                if self.depth_readout is not None:
                    # [c, S, D] x [L, S] -> [L, c, D]
                    per_layer = torch.einsum("csd,ls->lcd", part, self.depth_readout)
                else:
                    per_layer = part.transpose(0, 1)
                normed = _apply_rms_norm(per_layer, self.head_norm_weight, self.head_norm_eps)
                if self.head_bias is None:
                    hidden_lch = torch.bmm(normed, self.head_weight_t)
                else:
                    hidden_lch = torch.baddbmm(self.head_bias, normed, self.head_weight_t)
                k, v = self._hidden_chunk_to_kv(hidden_lch.to(self.dtype), pos[first:last])
                prefix[:, 0, header_len + first : header_len + last].copy_(k)
                prefix[:, 1, header_len + first : header_len + last].copy_(v)
        return prefix
