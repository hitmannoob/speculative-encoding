"""CPU unit tests for ``speculative_encoding.serving.vllm_looped_target``."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from speculative_encoding.serving.vllm_looped_target import (
    VLLMLoopedCacheWriter,
    align_prefix_length,
    project_head_visit,
    vllm_visit_schedule,
)
from speculative_encoding.translator.model import TargetGeometry, UnifiedConfig, UnifiedHead


class _FakeShortConv:
    def __init__(self, dynamic: bool = False):
        self.dynamic = dynamic

    def dynamic_taps(self, x: torch.Tensor):
        if not self.dynamic:
            return None
        return x[:, :4]


class _FakeAttn(nn.Module):
    def __init__(self, width: int, is_local: bool, kv_size: int = 8):
        super().__init__()
        self.is_local = is_local
        self.split_sizes = [8, 4, 8, 2, kv_size, kv_size]
        total_out = sum(self.split_sizes)
        self.qkvr = nn.Linear(width, total_out, bias=False)
        self.k_sconv = _FakeShortConv(dynamic=not is_local)
        self.v_sconv = _FakeShortConv(dynamic=not is_local)

    def forward(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
        return x_q


class _FakeLayer(nn.Module):
    def __init__(self, width: int, is_local: bool):
        super().__init__()
        self.attn = _FakeAttn(width, is_local=is_local)


class _FakeLoopDecoder(nn.Module):
    def __init__(self, vocab: int = 64, width: int = 16, num_layers: int = 6,
                 core_start: int = 2, core_end: int = 4, num_passes: int = 3):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=width,
            num_hidden_layers=num_layers,
            num_loop_passes=num_passes,
        )
        self.loop_core = range(core_start, core_end)
        self.embed_tokens = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList([_FakeLayer(width, is_local=(i % 2 == 0)) for i in range(num_layers)])

    def forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor):
        for layer_idx, pass_idx in vllm_visit_schedule(self):
            layer = self.layers[layer_idx]
            xk = inputs_embeds + (layer_idx + 1) * 0.1 + pass_idx * 0.01
            xv = inputs_embeds - (layer_idx + 1) * 0.1 - pass_idx * 0.01
            if layer.attn.is_local and pass_idx == 0:
                layer.attn(positions, xk, None, None, None, None, pass_idx)
            else:
                layer.attn(positions, inputs_embeds, xk, xv, None, None, pass_idx)
        return inputs_embeds


class _FakeVLLM:
    def __init__(self, decoder: _FakeLoopDecoder, chunk_size: int = 6):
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
        for start in range(0, total, self.chunk_size):
            end = min(total, start + self.chunk_size)
            emb = self.decoder.embed_tokens(torch.tensor(ids[start:end])).to(torch.bfloat16)
            self.decoder.forward(torch.arange(start, end), emb)
        return [{}]


@pytest.fixture()
def stub_vllm(monkeypatch):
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


def test_align_prefix_length_block64():
    assert align_prefix_length(2, 10, block_size=64, min_tail=4) == (0, 12)
    assert align_prefix_length(2, 66, block_size=64, min_tail=4) == (64, 4)
    assert align_prefix_length(2, 65, block_size=64, min_tail=4) == (0, 67)
    assert align_prefix_length(2, 130, block_size=64, min_tail=4) == (128, 4)
    assert align_prefix_length(2, 32766, block_size=64, min_tail=4) == (32704, 64)


def test_project_head_visit_matches_full_unified_head():
    torch.manual_seed(0)
    cfg = UnifiedConfig(width=32, decoder_streams=4, heads=4, ffn=64, encoder_blocks=1,
                        decoder_blocks=1, experts=1, top_k=1)
    head = UnifiedHead(TargetGeometry(20, 16), cfg).eval()
    states = torch.randn(7, 4, 32)
    full = head(states).to(torch.bfloat16)
    for visit in range(10):
        xk, xv = project_head_visit(head, states, visit, dtype=torch.bfloat16)
        assert torch.allclose(xk, full[:, 2 * visit], atol=1e-2, rtol=1e-2)
        assert torch.allclose(xv, full[:, 2 * visit + 1], atol=1e-2, rtol=1e-2)


def test_inject_prefix_writes_all_visits_across_header_and_chunks(stub_vllm):
    torch.manual_seed(2)
    dec = _FakeLoopDecoder(width=16, num_layers=6, core_start=2, core_end=4, num_passes=3)
    llm = _FakeVLLM(dec, chunk_size=6)
    calls = []

    def record_write(attn, pass_idx, k, v, k_dyn, v_dyn, positions, attn_md):
        calls.append((pass_idx, int(positions[0]), int(positions.shape[0]),
                      tuple(k.shape), tuple(v.shape), k_dyn is not None))

    writer = VLLMLoopedCacheWriter(llm, block_size=8, min_tail=4, write_visit_fn=record_write)
    cfg = UnifiedConfig(width=32, decoder_streams=4, heads=4, ffn=64, encoder_blocks=1,
                        decoder_blocks=1, experts=1, top_k=1)
    head = UnifiedHead(writer.target_geometry(), cfg).eval()

    header = [1, 2]
    doc = list(range(3, 23))  # total = 22 -> write_total = 16, tail = 6
    states = torch.randn(len(doc), 4, 32)

    res = writer.inject_prefix(
        header, doc, cache_salt="test-salt", states=states, head=head,
        get_attn_metadata=lambda: {"dummy": True},
    )
    assert res["write_total"] == 16
    assert res["tail_tokens"] == 6
    assert res["written_tokens"] == 16
    assert res["written_chunks"] == 3  # chunks of 6, 6, 4
    # 10 visits x 3 chunks = 30 write calls
    assert len(calls) == 30
    assert sum(c[2] for c in calls) == 16 * 10
