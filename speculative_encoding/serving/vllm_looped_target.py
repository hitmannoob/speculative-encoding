"""vLLM-native K/V + short-conv cache writer for Inkling 2 Mini as a receiver.

In ``vllm/vllm-openai:inkling-2-mini``, Inkling 2 Mini exposes:

* 48 paged ``FLASH_ATTN`` KV caches (``layers.[0-23].attn`` + ``layers.[6-17].attn.pass_caches``)
* 48 paged ``INKLING_SCONV_SWA`` short-conv caches (``layers.[0-23].conv_state`` + pass copies),
  packing the 4 conv streams ``(K, V, ATTN, MLP)`` head-major with ``sliding_window = kernel_size``.

``VLLMLoopedCacheWriter`` takes translated target streams ``[tokens, 96, 2304]`` (or translator
decoder states ``[tokens, L', width]`` + Inkling's ``UnifiedHead``, projected one visit at a time
to keep peak VRAM under ~150 MB even at 32k tokens) and writes all 48 visits' K/V and K/V
short-conv states **in-place** directly into vLLM's paged KV & conv caches via Inkling's own
Triton ``_attn_prologue_kernel`` (with ``FUSE_QR=False``, skipping all Q/R/Gate/Sink/O projections,
all 48 FlashAttention passes, all 48 MoE passes, and all AttnRes / hidden-conv passes).

Because the written prefix length is rounded down to vLLM's LCM prefix-cache block size (64 tokens
for Inkling 2 Mini), leaving ``tail >= 4`` real document tokens at the end:

1. Every block of the translated prefix is committed natively into vLLM's prefix cache.
2. When questions arrive on ``header + document + question``, vLLM hits 100% of the translated
   prefix blocks and natively runs only the last ``4..67`` tail document tokens + the question,
   populating the ``ATTN`` and ``MLP`` short-conv states with real activations automatically.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import torch
import torch.nn.functional as F

from speculative_encoding.serving.vllm_looped import vllm_visit_layers
from speculative_encoding.serving.vllm_writer import vllm_decoder
from speculative_encoding.translator.model import TargetGeometry

_SALT_COUNTER = itertools.count()


def vllm_visit_schedule(decoder) -> list[tuple[int, int]]:
    """Ordered ``(layer_idx, pass_idx)`` pairs matching ``Inkling2LoopModel.forward``."""

    core = getattr(decoder, "loop_core", None)
    config = getattr(decoder, "config", None)
    num_layers = len(decoder.layers)
    if core is None:
        start = int(config.loop_layer_index_start)
        end = int(config.loop_layer_index_end)
        passes = int(config.loop_num_passes)
    else:
        start, end = int(core.start), int(core.stop)
        passes = int(getattr(config, "num_loop_passes",
                             getattr(config, "loop_num_passes", 1)))
    visits = [(i, 0) for i in range(start)]
    visits += [(i, p) for p in range(passes) for i in range(start, end)]
    visits += [(i, 0) for i in range(end, num_layers)]
    return visits


def project_head_visit(head, states: torch.Tensor, visit: int,
                       dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """Project translator decoder ``states`` ``[T, S, D_tr]`` through ``UnifiedHead`` for ONLY
    visit ``visit``'s ``(x_k, x_v)`` streams ``(2*visit, 2*visit+1)``.

    Matches ``head(states)[:, 2*visit]`` and ``head(states)[:, 2*visit+1]`` while materializing
    only 2 streams instead of all 96 (150 MB instead of 14.5 GB at 32k tokens)."""

    from speculative_encoding import settings

    s0, s1 = 2 * visit, 2 * visit + 1
    with settings.autocast(states.device):
        if head.depth_readout is not None:
            w = head.depth_readout[s0:s1 + 1].to(states.dtype)
            pair = torch.einsum("tsd,ks->tkd", states, w)
            sk, sv = pair[:, 0], pair[:, 1]
        else:
            sk, sv = states[:, s0], states[:, s1]
        if states.device.type != "cuda":
            w_dtype = head.maps[s0].weight.dtype
            sk, sv = sk.to(w_dtype), sv.to(w_dtype)
        x_k = head.maps[s0](head.norms[s0](sk)).to(dtype)
        x_v = head.maps[s1](head.norms[s1](sv)).to(dtype)
    return x_k, x_v


def align_prefix_length(header_tokens: int, doc_tokens: int, *,
                        block_size: int = 64, min_tail: int = 4) -> tuple[int, int]:
    """Return ``(write_total, actual_tail)`` where ``write_total`` is a multiple of
    ``block_size`` and ``actual_tail = header_tokens + doc_tokens - write_total >= min_tail``.
    If the document is shorter than ``block_size + min_tail``, returns ``(0, total)``."""

    total = int(header_tokens) + int(doc_tokens)
    if total < block_size + min_tail:
        return 0, total
    write_total = ((total - min_tail) // block_size) * block_size
    if write_total <= header_tokens:
        return 0, total
    return write_total, total - write_total


def _launch_kv_prologue_only(
    attn,
    pass_idx: int,
    k: torch.Tensor,
    v: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    positions: torch.Tensor,
    attn_metadata: dict,
) -> None:
    """Run ONLY the K/V short-conv + L2-clip / RMS-norm + paged KV & conv-state cache write of
    ``Inkling2Attention`` (skipping Q/R/Gate/Sink/O and FlashAttention)."""

    from vllm.models.inkling2.nvidia.ops.sconv import (
        _SHIFT_PAD,
        _attn_prologue_kernel,
        _prologue_block_t,
    )
    from vllm.models.inkling2.nvidia.sconv import conv_metadata
    from vllm.triton_utils import triton

    layer_name, kv_cache = attn._pass_cache(pass_idx)
    conv_state = attn.conv_states[pass_idx]
    md = attn_metadata[layer_name]
    conv_md = conv_metadata(conv_state)
    assert conv_md is not None, f"missing conv_metadata for {conv_state.prefix}"
    key_cache, value_cache = attn._split_kv_cache(kv_cache)

    num_tokens = int(md.slot_mapping.shape[0])
    num_heads, head_dim = key_cache.shape[2], key_cache.shape[3]
    k_weight = attn.k_sconv.conv_weight
    v_weight = attn.v_sconv.conv_weight
    dynamic = k_dynamic is not None
    if dynamic:
        width = k_weight.shape[0]
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)

    k = k.contiguous()
    v = v.contiguous()
    if dynamic:
        k_dynamic = k_dynamic.contiguous()
        v_dynamic = v_dynamic.contiguous()

    block_t = _prologue_block_t(num_tokens)
    extent = attn.rel_proj_shifted.shape[2] - _SHIFT_PAD
    block_e = min(extent, 256)
    grid = (triton.cdiv(num_tokens, block_t), num_heads, 2)

    # FUSE_QR=False with grid.z=2 executes ONLY _kv_conv_tile; unused Q/R pointers are dead-code
    # eliminated by Triton but must still be valid device tensors for signature typing.
    _attn_prologue_kernel[grid](
        k,
        v,
        k_weight,
        v_weight,
        k_dynamic if dynamic else k_weight,
        v_dynamic if dynamic else v_weight,
        conv_state.kv_cache,
        key_cache,
        value_cache,
        md.slot_mapping,
        positions,
        conv_md.seq_idx,
        conv_md.slot_mapping,
        conv_md.block_table,
        conv_md.query_start,
        num_tokens,
        k.stride(0),
        v.stride(0),
        k_weight.stride(0),
        k_weight.stride(1),
        *dyn_strides,
        conv_state.kv_cache.stride(0),
        conv_state.kv_cache.stride(1),
        conv_state.kv_cache.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.shape[1],
        conv_md.block_table.stride(0),
        conv_md.block_table.shape[1],
        conv_state.kv_cache.shape[2],
        (width * (2 if dynamic else 1) + 1) ** -0.5,
        attn.qk_clip,
        1e-6,
        attn.eps,
        # Unused QR args (dead under FUSE_QR=False)
        k,
        k,
        attn.q_scale,
        attn.r_scale,
        None,
        attn.rel_proj_shifted,
        k,
        k,
        md.query_start_loc,
        md.seq_lens,
        k.stride(0),
        k.stride(0),
        attn.rel_clip,
        W=width,
        D=head_dim,
        DYNAMIC=dynamic,
        BT=block_t,
        HQ=attn.num_heads,
        D_REL=attn.d_rel,
        E=extent,
        SHIFT_W=attn.rel_proj_shifted.shape[2],
        HAS_TAU=False,
        BLOCK_HQ=max(triton.next_power_of_2(attn.num_heads), 16),
        BLOCK_E=block_e,
        QR_TOKENS=1,
        FUSE_QR=False,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )

    # Zero the trailing kernel_size slots of ATTN and MLP streams in conv_state.kv_cache so the
    # native tail tokens start from a clean zero conv state (matching HF LoopedTarget.write_prefix).
    tail_slots = conv_md.slot_mapping[max(0, num_tokens - width):num_tokens]
    tail_slots = tail_slots[tail_slots >= 0]
    if tail_slots.numel() > 0:
        n_blk = conv_state.kv_cache.shape[2]
        attn_off = conv_state.stream_ranges[2][0]
        conv_state.kv_cache[tail_slots // n_blk, :, tail_slots % n_blk, attn_off:] = 0


class VLLMLoopedCacheWriter:
    """In-place K/V + short-conv prefix writer for an in-process vLLM Inkling 2 Mini engine."""

    def __init__(self, llm, *, block_size: int | None = None, min_tail: int = 4,
                 write_visit_fn=None):
        self.llm = llm
        self.decoder = vllm_decoder(llm)
        self.layers = self.decoder.layers
        self.config = getattr(self.decoder, "config", None)
        self.visits = vllm_visit_layers(self.decoder)
        self.schedule = vllm_visit_schedule(self.decoder)
        self.min_tail = max(1, int(min_tail))
        self._write_visit_fn = write_visit_fn or _launch_kv_prologue_only
        if block_size is not None:
            self.block_size = int(block_size)
        elif hasattr(self.decoder, "_prefix_align"):
            try:
                self.block_size = int(self.decoder._prefix_align())
            except Exception:
                self.block_size = 64
        else:
            self.block_size = 64
        self._header_cache: dict[tuple[int, ...], torch.Tensor] = {}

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

    @property
    def target_streams(self) -> int:
        return 2 * len(self.schedule)

    def target_geometry(self) -> TargetGeometry:
        return TargetGeometry(self.target_streams, self.width)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Normed input embeddings matching HF Inkling2 ``get_input_embeddings``."""

        emb = self.decoder.embed_tokens(ids.to(self.device))
        if hasattr(self.decoder, "embed_norm"):
            emb = self.decoder.embed_norm(emb)
        return emb.to(self.dtype)

    @torch.no_grad()
    def capture_attention_inputs(self, prompt_ids: Sequence[int], *,
                                 cache_salt: str | None = None) -> torch.Tensor:
        """Run one native vLLM forward over ``prompt_ids`` and capture every visit's normalized
        ``(x_k, x_v)`` attention inputs: ``[len(prompt_ids), 2*visits, width]`` on ``self.device``.

        Used once per unique header (2 tokens) to capture exact header attention inputs, and for
        full-document parity self-checks."""

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        ids = [int(t) for t in prompt_ids]
        total = len(ids)
        captured = torch.empty((total, self.target_streams, self.width),
                               dtype=self.dtype, device=self.device)
        state = {"p0": 0, "T": 0, "visit": 0, "seen": 0}
        orig_forward = self.decoder.forward
        orig_attns = [layer.attn.forward for layer in self.layers]

        def wrapped_forward(positions: torch.Tensor, inputs_embeds: torch.Tensor):
            T = int(positions.shape[0])
            p0 = int(positions[0].item())
            state["p0"], state["T"], state["visit"] = p0, T, 0
            if p0 < total:
                state["seen"] += min(T, total - p0)
            return orig_forward(positions, inputs_embeds)

        def make_attn_hook(orig_fn, is_local: bool):
            def hooked(positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
                p0, T = state["p0"], state["T"]
                if p0 < total:
                    v = state["visit"]
                    state["visit"] = v + 1
                    take = min(T, total - p0)
                    xk = x_q if (is_local and x_k is None) else x_k
                    xv = x_q if (is_local and x_v is None) else x_v
                    captured[p0:p0 + take, 2 * v].copy_(xk[:take].to(self.dtype))
                    captured[p0:p0 + take, 2 * v + 1].copy_(xv[:take].to(self.dtype))
                return orig_fn(positions, x_q, x_k, x_v, tau, out, pass_idx)
            return hooked

        self.decoder.forward = wrapped_forward
        for layer, orig_fn in zip(self.layers, orig_attns):
            layer.attn.forward = make_attn_hook(orig_fn, bool(getattr(layer.attn, "is_local", False)))
        try:
            salt = cache_salt or f"__inkling_cap_{next(_SALT_COUNTER)}"
            self.llm.generate(
                [TokensPrompt(prompt_token_ids=ids, cache_salt=salt)],
                SamplingParams(temperature=0.0, max_tokens=1),
                use_tqdm=False,
            )
        finally:
            self.decoder.forward = orig_forward
            for layer, orig_fn in zip(self.layers, orig_attns):
                layer.attn.forward = orig_fn
        if state["seen"] != total:
            raise RuntimeError(
                f"captured {state['seen']} tokens, expected {total} "
                f"(use a fresh cache_salt to avoid prefix cache hits during capture)")
        return captured

    def header_streams(self, header_ids: Sequence[int]) -> torch.Tensor:
        """Cached ``[len(header_ids), 2*visits, width]`` native attention inputs for a header."""

        key = tuple(int(t) for t in header_ids)
        cached = self._header_cache.get(key)
        if cached is None:
            cached = self.capture_attention_inputs(key)
            self._header_cache[key] = cached
        return cached

    def _project_kv(self, attn, x_k: torch.Tensor, x_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = attn.qkvr.weight
        q_side = sum(attn.split_sizes[:4])
        kv_size = attn.split_sizes[4]
        k_end = q_side + kv_size
        try:
            from vllm.models.inkling2.nvidia.ops.linear import linear as vllm_linear
            k = vllm_linear(x_k, w[q_side:k_end])
            v = vllm_linear(x_v, w[k_end:k_end + kv_size])
        except Exception:
            k = F.linear(x_k.to(w.dtype), w[q_side:k_end])
            v = F.linear(x_v.to(w.dtype), w[k_end:k_end + kv_size])
        return k, v

    @torch.no_grad()
    def inject_prefix(
        self,
        header_ids: Sequence[int],
        doc_ids: Sequence[int],
        *,
        cache_salt: str,
        streams: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
        head=None,
        header_streams: torch.Tensor | None = None,
        min_tail: int | None = None,
        get_attn_metadata=None,
    ) -> dict:
        """Write ``write_total`` block-aligned prefix tokens directly into vLLM's paged KV &
        short-conv caches under ``cache_salt`` using K/V-only projection + Triton conv prologue.

        Pass either:
        * ``streams``: precomputed ``[>=write_total, 96, width]`` (header + doc) attention inputs; or
        * ``states`` ``[doc_tokens, L', width]`` + ``head`` (``UnifiedHead``) + optional
          ``header_streams`` (captured once automatically if omitted).

        Returns a dict with ``write_total``, ``tail_tokens``, ``written_chunks``.
        """

        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        if streams is None and (states is None or head is None):
            raise ValueError("pass either streams or (states, head)")
        header = [int(t) for t in header_ids]
        doc = [int(t) for t in doc_ids]
        tail_req = self.min_tail if min_tail is None else max(1, int(min_tail))
        write_total, actual_tail = align_prefix_length(
            len(header), len(doc), block_size=self.block_size, min_tail=tail_req)
        if write_total == 0:
            return {"write_total": 0, "tail_tokens": actual_tail, "written_chunks": 0}

        if streams is None:
            hdr = header_streams if header_streams is not None else self.header_streams(header)
        else:
            hdr = None

        if get_attn_metadata is None:
            from vllm.forward_context import get_forward_context
            get_attn_metadata = lambda: get_forward_context().attn_metadata

        full_ids = (header + doc)[:write_total]
        hdr_len = len(header)
        orig_forward = self.decoder.forward
        stats = {"chunks": 0, "tokens": 0}

        def kv_only_forward(positions: torch.Tensor, inputs_embeds: torch.Tensor):
            T = int(positions.shape[0])
            p0 = int(positions[0].item())
            p1 = p0 + T
            if int(positions[-1].item()) != p1 - 1:
                raise RuntimeError(f"non-contiguous positions [{p0}..{int(positions[-1].item())}]")
            attn_md = get_attn_metadata()
            if isinstance(attn_md, dict) and p1 <= write_total:
                stats["chunks"] += 1
                stats["tokens"] += T
                # Move this chunk's decoder states to GPU ONCE (not 48x inside the visit loop).
                st_chunk = None
                if streams is None and p1 > hdr_len:
                    st_start = max(0, p0 - hdr_len)
                    st_chunk = states[st_start:p1 - hdr_len].to(self.device, non_blocking=True)
                for visit, (layer_idx, pass_idx) in enumerate(self.schedule):
                    layer = self.layers[layer_idx]
                    attn = layer.attn
                    if streams is not None:
                        x_k = streams[p0:p1, 2 * visit].to(self.device, self.dtype, non_blocking=True)
                        x_v = streams[p0:p1, 2 * visit + 1].to(self.device, self.dtype, non_blocking=True)
                    else:
                        if p1 <= hdr_len:
                            x_k = hdr[p0:p1, 2 * visit]
                            x_v = hdr[p0:p1, 2 * visit + 1]
                        elif p0 >= hdr_len:
                            x_k, x_v = project_head_visit(head, st_chunk, visit, self.dtype)
                        else:
                            # Chunk spans header -> document boundary
                            dk, dv = project_head_visit(head, st_chunk, visit, self.dtype)
                            x_k = torch.cat((hdr[p0:hdr_len, 2 * visit], dk), dim=0)
                            x_v = torch.cat((hdr[p0:hdr_len, 2 * visit + 1], dv), dim=0)
                    k, v = self._project_kv(attn, x_k, x_v)
                    k_dyn = attn.k_sconv.dynamic_taps(x_k)
                    v_dyn = attn.v_sconv.dynamic_taps(x_v)
                    self._write_visit_fn(attn, pass_idx, k, v, k_dyn, v_dyn, positions, attn_md)
            return inputs_embeds.new_zeros(inputs_embeds.shape)

        self.decoder.forward = kv_only_forward
        try:
            self.llm.generate(
                [TokensPrompt(prompt_token_ids=full_ids, cache_salt=cache_salt)],
                SamplingParams(temperature=0.0, max_tokens=1),
                use_tqdm=False,
            )
        finally:
            self.decoder.forward = orig_forward
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "write_total": write_total,
            "tail_tokens": actual_tail,
            "written_chunks": stats["chunks"],
            "written_tokens": stats["tokens"],
        }


__all__ = [
    "VLLMLoopedCacheWriter",
    "align_prefix_length",
    "project_head_visit",
    "vllm_visit_schedule",
]
