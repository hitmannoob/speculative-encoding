"""CPU unit tests for ``speculative_encoding.serving.vllm_looped`` (no GPU or real vLLM needed)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from speculative_encoding.serving.vllm_looped import VLLMLoopedSource, vllm_visit_layers


class _FakeRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _FakeInklingLoopDecoder(nn.Module):
    """Minimal stand-in for ``vllm.models.inkling2.nvidia.loop.Inkling2LoopModel``."""

    def __init__(self, vocab: int = 64, width: int = 16, num_layers: int = 6,
                 core_start: int = 2, core_end: int = 4, num_passes: int = 3):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=width,
            num_hidden_layers=num_layers,
            num_loop_passes=num_passes,
            layer_types=("sliding_attention",) * num_layers,
        )
        self.loop_core = range(core_start, core_end)
        self.embed_tokens = nn.Embedding(vocab, width)
        self.embed_norm = _FakeRMSNorm(width)
        self.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
        self.block_size = 2

    def _run_layer(self, i: int, pass_idx: int, stack: torch.Tensor, num_blocks: int,
                   positions: torch.Tensor):
        first = (i % self.block_size) == 0
        partial = stack[num_blocks]
        if first:
            num_blocks += 1
        # Deterministic tag encoding (layer, pass, position) so every stream & chunk is distinct
        delta = (i + 1) * 0.1 + (pass_idx + 1) * 0.01 + positions.float().unsqueeze(-1) * 0.001
        stack[num_blocks] = (partial + delta).to(stack.dtype)
        return num_blocks, stack[num_blocks]

    def forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor):
        num_tokens, hidden = inputs_embeds.shape
        stack = inputs_embeds.new_empty((len(self.layers) + 2, num_tokens, hidden))
        stack[0].copy_(inputs_embeds)
        core = self.loop_core
        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(self.config.num_loop_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, len(self.layers))]
        num_blocks = 0
        for i, pass_idx in visits:
            if i == core.start and pass_idx == 0:
                prelude_blocks = num_blocks
                prelude_partial = stack[num_blocks].clone()
            elif i == core.start:
                num_blocks = prelude_blocks
                stack[num_blocks].copy_(prelude_partial)
            num_blocks, out = self._run_layer(i, pass_idx, stack, num_blocks, positions)
        return out


class _FakeVLLM:
    """Mimics ``vllm.LLM`` in-process hierarchy + chunked prefill + optional decode step."""

    def __init__(self, decoder: _FakeInklingLoopDecoder, chunk_size: int = 5):
        self.decoder = decoder
        self.chunk_size = chunk_size
        wrapper = SimpleNamespace(model=decoder)
        runner = SimpleNamespace(model=wrapper)
        worker = SimpleNamespace(model_runner=runner)
        executor = SimpleNamespace(driver_worker=worker)
        core = SimpleNamespace(model_executor=executor)
        self.llm_engine = SimpleNamespace(engine_core=core)

    def generate(self, prompts, sampling_params, use_tqdm=False):
        ids = prompts[0]["prompt_token_ids"]
        total = len(ids)
        # Simulate chunked prefill
        for start in range(0, total, self.chunk_size):
            end = min(total, start + self.chunk_size)
            chunk_ids = torch.tensor(ids[start:end], dtype=torch.long)
            emb = self.decoder.embed_norm(self.decoder.embed_tokens(chunk_ids)).to(torch.bfloat16)
            positions = torch.arange(start, end, dtype=torch.long)
            self.decoder.forward(positions, emb)
        # Simulate decode steps if max_tokens > 1
        max_tokens = getattr(sampling_params, "max_tokens", 1)
        for step in range(max_tokens - 1):
            tok = torch.tensor([1], dtype=torch.long)
            emb = self.decoder.embed_norm(self.decoder.embed_tokens(tok)).to(torch.bfloat16)
            pos = torch.tensor([total + step], dtype=torch.long)
            self.decoder.forward(pos, emb)
        return [{"generated": [1] * max_tokens}]


@pytest.fixture()
def stub_vllm_modules(monkeypatch):
    vllm_mod = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, temperature=0.0, max_tokens=1, **kwargs):
            self.temperature = temperature
            self.max_tokens = max_tokens

    vllm_mod.SamplingParams = SamplingParams
    inputs_mod = types.ModuleType("vllm.inputs")

    def TokensPrompt(prompt_token_ids, **kwargs):
        return {"prompt_token_ids": list(prompt_token_ids), **kwargs}

    inputs_mod.TokensPrompt = TokensPrompt
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs_mod)


def test_visit_layers_matches_loop_schedule():
    dec = _FakeInklingLoopDecoder(num_layers=6, core_start=2, core_end=4, num_passes=3)
    # Prelude [0,1] + core [2,3]*3 + coda [4,5] = 10 visits
    assert vllm_visit_layers(dec) == [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]


def test_chunked_prefill_matches_single_shot_exactly(stub_vllm_modules):
    torch.manual_seed(0)
    dec = _FakeInklingLoopDecoder(num_layers=6, core_start=2, core_end=4, num_passes=3)
    ids = [3, 7, 11, 15, 2, 9, 4, 12, 8, 1, 6, 13]

    # Single-shot reference
    src_full = VLLMLoopedSource(_FakeVLLM(dec, chunk_size=100))
    ref = src_full.read_hidden_states(ids)
    src_full.close()

    # Chunked prefill (chunk_size=5 -> chunks of 5, 5, 2)
    src_chunked = VLLMLoopedSource(_FakeVLLM(dec, chunk_size=5))
    got = src_chunked.read_hidden_states(ids)
    src_chunked.close()

    assert got.shape == (len(ids), 11, 16)
    assert torch.equal(got, ref)


def test_source_rows_host_drops_header_and_ignores_decode_steps(stub_vllm_modules):
    torch.manual_seed(1)
    dec = _FakeInklingLoopDecoder(num_layers=6, core_start=2, core_end=4, num_passes=3)
    llm = _FakeVLLM(dec, chunk_size=4)
    src = VLLMLoopedSource(llm)
    header = [1, 2, 3]
    doc = [10, 11, 12, 13, 14, 15, 16]

    rows_prefill = src.source_rows_host(header, doc, torch.device("cpu"))
    assert rows_prefill.shape == (len(doc), 11, 16)
    snap_prefill = rows_prefill[:].clone()

    # Now run live generation (max_tokens=5): decode tokens must NOT corrupt captured prompt rows
    from vllm import SamplingParams
    outputs, rows_gen = src.generate_and_capture(
        header + doc, SamplingParams(max_tokens=5), header_tokens=len(header), device="cpu")
    assert outputs == [{"generated": [1, 1, 1, 1, 1]}]
    assert torch.equal(rows_gen[:], snap_prefill)
    src.close()


def test_model_handle_to_noop_and_close_restores(stub_vllm_modules):
    dec = _FakeInklingLoopDecoder()
    orig_fwd = dec.forward
    orig_run = dec._run_layer
    src = VLLMLoopedSource(_FakeVLLM(dec))
    assert dec.forward is not orig_fwd
    assert src.model.to("cpu") is src.model
    assert src.source_geometry().streams == 11
    assert src.source_geometry().width == 16
    with pytest.raises(NotImplementedError):
        src.target_geometry()
    src.close()
    assert dec.forward == orig_fwd
    assert dec._run_layer == orig_run


def test_incomplete_capture_raises(stub_vllm_modules):
    dec = _FakeInklingLoopDecoder()
    llm = _FakeVLLM(dec, chunk_size=100)
    # Simulate prefix caching skipping the first half of the prompt
    def skip_generate(prompts, sampling_params, use_tqdm=False):
        ids = prompts[0]["prompt_token_ids"]
        emb = dec.embed_norm(dec.embed_tokens(torch.tensor(ids[4:]))).to(torch.bfloat16)
        dec.forward(torch.arange(4, len(ids)), emb)
        return [{}]

    llm.generate = skip_generate
    src = VLLMLoopedSource(llm)
    with pytest.raises(RuntimeError, match="captured"):
        src.source_rows_host([1, 2], [3, 4, 5, 6, 7, 8], torch.device("cpu"))
    src.close()
