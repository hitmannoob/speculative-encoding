"""Training a looped model's receiver head (Inkling 2 Mini as a target) on CPU: a tiny Qwen3
sends, a tiny Inkling2Loop receives; only the new head moves (see tests/test_looped.py for
the tiny models).

    modal run scripts/modal_tests.py --args "tests/test_training_receiver.py -s"
"""

from __future__ import annotations

import pytest
import torch

from speculative_encoding import checkpoints, training
from speculative_encoding import prompts as se_prompts
from speculative_encoding.looped_target import LoopedTarget
from speculative_encoding.models import load_tokenizer
from speculative_encoding.translator.model import UnifiedConfig, UnifiedTranslator, _key

from test_looped import DOCUMENT, LOOPED, TARGET, tiny_inkling, tiny_qwen3

CONFIG = {**se_prompts.SERVING_CONFIG, "name": se_prompts.SERVING_ARM}


@pytest.fixture(scope="module")
def setup():
    try:
        tokenizer = load_tokenizer(LOOPED)
    except OSError as error:
        pytest.skip(f"Inkling 2 Mini tokenizer unavailable: {error}")
    receiver = LoopedTarget(tiny_inkling(len(tokenizer)).model, LOOPED, check=False, tail=0)
    sender, sender_tokenizer = tiny_qwen3()
    torch.manual_seed(5)
    translator = UnifiedTranslator({}, source_geometries={TARGET: sender.source_geometry()},
                                   config=UnifiedConfig(width=64, heads=4, ffn=128, experts=4,
                                                        top_k=2, encoder_blocks=1,
                                                        decoder_blocks=2, window=8))
    with torch.no_grad():
        for parameter in translator.parameters():
            if parameter.dim() > 1 and not parameter.any():
                parameter.normal_(0.0, 0.05)
    checkpoints.add_target(translator, LOOPED, receiver.target_geometry(), state_init="random")
    translator.eval()
    initial = {k: v.clone() for k, v in checkpoints.target_state(translator, LOOPED).items()}
    row = se_prompts.chat_row("test", "lease", DOCUMENT, question="Who signed for Bluewater?",
                              target="Tomas Reyes signed for Bluewater Cargo.")
    sample = se_prompts.make_sample(row, sender_tokenizer, tokenizer, kind="task", config=CONFIG)
    ids = torch.tensor(sample.source.header_ids + sample.source.doc_ids)
    rows = sender.read_hidden_states(ids)[len(sample.source.header_ids):]
    return translator, receiver, sample, rows, initial


def fit(setup, stage, steps, lr):
    """Train the receiver head from its initial weights (each test starts fresh)."""

    translator, receiver, sample, rows, initial = setup
    checkpoints.load_target_state(translator, LOOPED, initial)
    head = f"heads.{_key(LOOPED)}."
    frozen = {k: v.clone() for k, v in translator.state_dict().items() if not k.startswith(head)}
    trainable = training.freeze_all_but_target(translator, LOOPED)
    training.checkpoint_blocks(translator)
    optimizer = torch.optim.Adam(trainable, lr=lr)
    prepared = training.prepare(receiver, sample, rows, "cpu", stage=stage)
    losses = []
    for _ in range(steps):
        hidden = training.translate(translator, TARGET, prepared, receiver)
        loss = training.loss_for(stage, receiver, prepared, hidden)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    for k, v in translator.state_dict().items():
        if k in frozen:
            assert torch.equal(v, frozen[k]), f"frozen weight {k} changed"
    return losses


def test_receiver_head_geometry(setup):
    translator, receiver = setup[0], setup[1]
    head = translator.head(LOOPED)
    assert len(head.maps) == receiver.target_streams == 20
    state = checkpoints.target_state(translator, LOOPED)
    checkpoints.load_target_state(translator, LOOPED, {k: v.clone() for k, v in state.items()})


def test_stage1_fits_the_receivers_cache(setup):
    losses = fit(setup, 1, 30, 3e-2)
    print("\nstage 1", [round(x, 3) for x in losses[::5]], round(losses[-1], 3))
    assert losses[-1] < 0.6 * losses[0], losses


def test_stage2_reduces_the_kl(setup):
    losses = fit(setup, 2, 20, 3e-3)
    print("\nstage 2", [round(x, 4) for x in losses[::4]], round(losses[-1], 4))
    assert losses[-1] < 0.7 * losses[0], losses


def test_add_target_mean_from_checkpoint_states(tmp_path):
    config = UnifiedConfig(width=32, heads=4, ffn=64, experts=4, top_k=2, encoder_blocks=1,
                           decoder_blocks=1, window=4, decoder_streams=3)
    full = UnifiedTranslator({"a": {"layers": 4, "width": 16}, "b": {"layers": 6, "width": 16}},
                             source_geometries={"s": {"streams": 5, "width": 16}}, config=config)
    checkpoints.write_split(full, tmp_path, dtype=None)
    references = checkpoints.checkpoint_head_states(tmp_path)
    assert sorted(references) == ["a", "b"] and tuple(references["a"].shape) == (3, 32)
    bare = checkpoints.load_checkpoint(tmp_path, sources=["s"], targets=[])
    with pytest.raises(ValueError):
        checkpoints.add_target(bare, "new", checkpoints.TargetGeometry(7, 16))
    checkpoints.add_target(bare, "new", checkpoints.TargetGeometry(7, 16), references=references)
    torch.testing.assert_close(bare.head("new").state,
                               (references["a"] + references["b"]) / 2)
