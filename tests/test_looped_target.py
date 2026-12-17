"""LoopedTarget on CPU: writing a looped model's cache from its own attention inputs reproduces
its keys and values exactly; the continuation's error measures the reset convolution states.

    uv run pytest tests/test_looped_target.py -q
"""

from __future__ import annotations

import pytest
import torch

from speculative_encoding import looped
from speculative_encoding.looped_target import LoopedTarget
from speculative_encoding.models import load_tokenizer

from test_looped import LOOPED, tiny_inkling


@pytest.fixture(scope="module")
def target():
    import transformers

    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("Inkling 2 Mini (inkling2_loop) requires transformers >= 5.24.1")
    try:
        tokenizer = load_tokenizer(LOOPED)
    except (OSError, ValueError) as error:
        pytest.skip(f"Inkling 2 Mini tokenizer unavailable: {error}")
    source = tiny_inkling(len(tokenizer))
    return LoopedTarget(source.model, LOOPED, check=False)


def test_streams_and_geometry(target):
    assert len(target.visits) == 10 and target.target_streams == 20
    assert target.target_geometry().layers == 20
    ids = target.probe_ids(7)
    streams = target.attention_inputs(ids)
    assert tuple(streams.shape) == (7, 20, 64)
    # Outside the loop's later passes a visit's key and value inputs are the same tensor.
    torch.testing.assert_close(streams[:, 0], streams[:, 1])
    # A later-pass visit gates them separately.
    assert not torch.allclose(streams[:, 2 * 6], streams[:, 2 * 6 + 1])


def test_cache_offsets_match_the_model(target):
    # 6 layers, layers 2-3 looped 3 times: visits 0,1 | 2,3 | 4,5 | 6,7 | 8,9 (layers 4, 5).
    offsets = [target._cache_offset(v) for v in range(10)]
    assert offsets == [0, 0, 0, 0, 4, 4, 6, 6, 0, 0]
    layers = looped.visit_layers(target.config)
    assert [layer + offset for layer, offset in zip(layers, offsets)] == [
        0, 1, 2, 3, 6, 7, 8, 9, 4, 5]


def test_writer_reproduces_keys_and_values(target):
    report = target.target_check(tokens=12, header=3, continuation=5, tails=(0, 4))
    assert report["noise"]["kv_max"] < 1e-4
    for tail, result in report["tails"].items():
        assert result["kv_max"] < 1e-5, (tail, result)
        assert result["visits_captured"] == 10
        assert result["continuation_logits"] < 1.0


def test_writer_is_differentiable(target):
    ids = target.probe_ids(10)
    streams = target.attention_inputs(ids)[3:].clone().requires_grad_(True)
    header = target.native_prefix(ids[:3])
    _, captured = target.write_prefix(ids[3:], streams, header, torch.arange(3, 10), capture=True,
                                      tail=0)
    loss = sum(keys.float().square().mean() + values.float().square().mean()
               for keys, values in captured.values())
    loss.backward()
    assert streams.grad is not None and streams.grad.abs().sum() > 0


def test_chunked_writer_matches_one_pass(target):
    ids = target.probe_ids(40)
    streams = target.attention_inputs(ids)[4:]
    header = target.native_prefix(ids[:4])
    positions = torch.arange(4, 40)
    whole, whole_kv = target.write_prefix(ids[4:], streams, header, positions, capture=True,
                                          tail=0)
    target.chunk = 7
    try:
        chunked, chunked_kv = target.write_prefix(ids[4:], streams, header, positions,
                                                  capture=True, tail=4)
        chunked0, chunked0_kv = target.write_prefix(ids[4:], streams, header, positions,
                                                    capture=True, tail=0)
    finally:
        target.chunk = 2048
    for visit, (keys, values) in whole_kv.items():
        torch.testing.assert_close(chunked0_kv[visit][0], keys, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(chunked0_kv[visit][1], values, rtol=1e-4, atol=1e-5)
    for a, b in zip(whole.layers, chunked0.layers):
        torch.testing.assert_close(a.keys, b.keys, rtol=1e-4, atol=1e-5)
    assert len(chunked_kv) == len(whole_kv)
