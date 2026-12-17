"""speculative_encoding.training on CPU: a looped source's new weights fit one document
against a frozen tiny translator and target, both stages (see tests/test_looped.py for the
tiny models).

    uv run pytest tests/test_training.py -q
"""

from __future__ import annotations

import pytest
import torch

from speculative_encoding import checkpoints, training
from speculative_encoding import prompts as se_prompts
from speculative_encoding.models import load_tokenizer
from speculative_encoding.translator.model import UnifiedConfig, UnifiedTranslator

from test_looped import DOCUMENT, LOOPED, TARGET, tiny_inkling, tiny_qwen3

CONFIG = {**se_prompts.SERVING_CONFIG, "name": se_prompts.SERVING_ARM}


@pytest.fixture(scope="module")
def setup():
    import transformers

    if not hasattr(transformers, "Inkling2LoopForCausalLM"):
        pytest.skip("Inkling 2 Mini (inkling2_loop) requires transformers >= 5.24.1")
    try:
        tokenizer = load_tokenizer(LOOPED)
    except (OSError, ValueError) as error:
        pytest.skip(f"Inkling 2 Mini tokenizer unavailable: {error}")
    source = tiny_inkling(len(tokenizer))
    target, target_tokenizer = tiny_qwen3()
    torch.manual_seed(3)
    translator = UnifiedTranslator(
        {TARGET: target.target_geometry()}, source_geometries={},
        config=UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2, encoder_blocks=1,
                             decoder_blocks=2, window=8))
    with torch.no_grad():  # trained-like shared weights: zero output maps would block grads
        for parameter in translator.parameters():
            if parameter.dim() > 1 and not parameter.any():
                parameter.normal_(0.0, 0.05)
    checkpoints.add_source(translator, LOOPED, source.source_geometry())
    translator.eval()
    row = se_prompts.chat_row("test", "lease", DOCUMENT, question="Who signed for Bluewater?",
                              target="Tomas Reyes signed for Bluewater Cargo.")
    sample = se_prompts.make_sample(row, tokenizer, target_tokenizer, kind="task", config=CONFIG)
    ids = torch.tensor(sample.source.header_ids + sample.source.doc_ids)
    rows = source.read_hidden_states(ids)[len(sample.source.header_ids):]
    return translator, target, sample, rows


def fit(setup, stage, steps, lr):
    translator, target, sample, rows = setup
    shared = {name: value.clone() for name, value in translator.state_dict().items()
              if LOOPED.replace(".", "_") not in name}
    trainable = training.freeze_all_but_source(translator, LOOPED)
    training.checkpoint_blocks(translator)
    optimizer = torch.optim.Adam(trainable, lr=lr)
    prepared = training.prepare(target, sample, rows, "cpu", stage=stage)
    losses = []
    for _ in range(steps):
        hidden = training.translate(translator, LOOPED, prepared, target)
        loss = training.loss_for(stage, target, prepared, hidden)
        optimizer.zero_grad()
        loss.backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
        optimizer.step()
        losses.append(loss.item())
    for name, value in translator.state_dict().items():
        if name in shared:
            assert torch.equal(value, shared[name]), f"shared weight {name} changed"
    return losses


def test_stage1_fits_the_native_cache(setup):
    losses = fit(setup, 1, 30, 3e-2)
    assert losses[-1] < 0.6 * losses[0], losses


def test_stage2_reduces_the_kl(setup):
    losses = fit(setup, 2, 20, 1e-2)
    assert losses[-1] < 0.7 * losses[0], losses


def test_balanced_gradient_equalizes_norms():
    small, large = [torch.ones(3)], [torch.full((3,), 10.0)]
    (combined,) = training.balanced_gradient([small, large])
    # Both rescaled to the mean norm, then averaged: the large one no longer dominates.
    torch.testing.assert_close(combined, torch.full((3,), 5.5))


def test_learning_rate_schedule():
    assert training.learning_rate(0, base=1.0, warmup=10, steps=100, schedule="cosine") == 0.1
    assert training.learning_rate(10, base=1.0, warmup=10, steps=100,
                                  schedule="cosine") == pytest.approx(1.0)
    assert training.learning_rate(100, base=1.0, warmup=10, steps=100,
                                  schedule="cosine") == pytest.approx(0.1)
    assert training.learning_rate(50, base=2.0, warmup=10, steps=100,
                                  schedule="constant") == 2.0
