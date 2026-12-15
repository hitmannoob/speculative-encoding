"""CPU checks for the optional Modal long-QA trainer."""

import pytest
import torch

pytest.importorskip("modal")

from scripts import longqa_inkling as pilot
from speculative_encoding import prompts, training
from speculative_encoding.translator.model import UnifiedConfig, UnifiedTranslator
from test_looped import DOCUMENT, LOOPED, TARGET, tiny_qwen3


def test_only_lost_answers_get_extra_weight():
    assert pilot.failure_weight(True, False) == 3
    assert all(pilot.failure_weight(*pair) == 1 for pair in
               [(True, True), (False, True), (False, False)])


@pytest.fixture
def tiny_trainer():
    torch.manual_seed(1)
    receiver, tokenizer = tiny_qwen3()
    trainer = object.__new__(pilot.LongQATrainer)
    trainer.torch, trainer.se_prompts, trainer.training = torch, prompts, training
    trainer.receivers, trainer.device, trainer.stage = {TARGET: (receiver, tokenizer)}, "cpu", 2
    trainer.source_tokenizer, trainer.config = tokenizer, prompts.SERVING_CONFIG
    trainer.mined = []
    translator = UnifiedTranslator(
        {TARGET: receiver.target_geometry()}, source_geometries={LOOPED: receiver.source_geometry()},
        config=UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2, encoder_blocks=1,
                             decoder_blocks=2, window=8))
    with torch.no_grad():
        for p in translator.parameters():
            if p.dim() > 1 and not p.any():
                p.normal_(0., .05)
    trainer.translator = translator.eval()
    trainer.trainable = training.freeze_all_but_source(translator, LOOPED)
    trainer.targets, trainer.resident_receivers = [TARGET], True
    trainer._receivers_on_gpu = True
    trainer.step, trainer.docs_seen = 0, 0
    return trainer


def test_shared_prefix_matches_independent_weighted_losses(monkeypatch, tiny_trainer):
    trainer = tiny_trainer
    receiver, tokenizer = trainer.receivers[TARGET]
    questions = [{"id": "fact", "question": "Which year?", "gold": "2021", "grade": "short"},
                 {"id": "choice", "question": "A) Mira or B) John?", "gold": "A",
                  "grade": "choice", "letters": "AB"}]
    row = {"id": "lease", "source": "test", "kind": "choice", "document": DOCUMENT,
           "question": questions[0]["question"], "answer": questions[0]["gold"],
           "queries": questions}
    sample = trainer._build_samples(row)[TARGET]
    row["tokens"] = len(sample.source.doc_ids)
    source_rows = receiver.read_hidden_states(torch.tensor(
        sample.source.header_ids + sample.source.doc_ids))[len(sample.source.header_ids):]
    # Compare to two full independent teacher-forced passes. Only the second
    # continuation loses a correct answer. Simulate generation consuming the prefix.
    refs = []
    for q in questions:
        one = dict(row, question=q["question"], answer=q["gold"])
        single = trainer._build_samples(one)[TARGET]
        refs.append(pilot.train.SingleGPUTrainer._document_loss(
            trainer, one, TARGET, single, source_rows))
    replies = iter(["2021", "2021", "A", "B"])

    def respond(cache, after, start, **kwargs):
        assert cache.get_seq_length() == start
        receiver.forward(after, torch.arange(start, start + len(after)), cache)
        return tokenizer.encode(next(replies), add_special_tokens=False)

    monkeypatch.setattr(receiver, "greedy", respond)
    loss = trainer._document_loss(row, TARGET, sample, source_rows)
    assert [m["weight"] for m in trainer.mined] == [1, 3]
    torch.testing.assert_close(loss, (refs[0] + 3 * refs[1]) / 2, atol=1e-5, rtol=1e-4)
    grads = torch.autograd.grad(loss, trainer.trainable)
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)
    assert not any(p.requires_grad for p in receiver.model.parameters())
    with pytest.raises(ValueError, match="truncated"):
        trainer._document_loss(dict(row, tokens=row["tokens"] + 1), TARGET, sample, source_rows)


def test_record_pairs_preserves_checkpoint_grades(monkeypatch, tiny_trainer, tmp_path):
    trainer = tiny_trainer
    receiver, tokenizer = trainer.receivers[TARGET]
    contract = tmp_path / "sample_document.txt"
    contract.write_text(DOCUMENT)
    monkeypatch.setattr(pilot.train, "Path", lambda path: contract)
    monkeypatch.setattr(pilot.train, "CONTRACT", [])
    rows = [dict(source="test", id=kind, kind=kind, document=DOCUMENT,
                 question="Which year?", answer="2021") for kind in ("qa", "long_qa")]
    samples = trainer._build_samples(rows[0])
    source = samples[TARGET].source
    states = receiver.read_hidden_states(torch.tensor(
        source.header_ids + source.doc_ids))[len(source.header_ids):]
    monkeypatch.setattr(trainer, "extract_source_rows", lambda rs: [(r, samples, states) for r in rs])
    yes, no = (tokenizer.encode(s, add_special_tokens=False) for s in ("2021", "1996"))
    monkeypatch.setattr(receiver, "generate", lambda *a, **kw: yes)
    monkeypatch.setattr(receiver, "greedy", lambda *a, **kw: no)
    plain = trainer.evaluate(rows)
    paired = trainer.evaluate(rows, record_pairs=True)
    assert paired.pop("pairs") == [
        {"receiver": TARGET, "id": kind, "long": kind == "long_qa", "native": True,
         "translated": False} for kind in ("qa", "long_qa")]
    for field in ("qa", "qa_long", "loss"):
        assert plain[field] == paired[field]


def test_step100_uses_existing_step625_native_answers(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    ev, reference = pilot.ev, pilot.reference
    suite = str(tmp_path / "questions.jsonl")
    state = "source-inkling2-mini-step100.pt"
    question = dict(task="boolq", id="one", gold="yes", document="Text", question="Q?", grade="yesno")
    pilot.write_rows(tmp_path / "questions.jsonl", [question])
    baseline = ev._suite_path(reference.BASE, TARGET, reference.STATE, suite)
    original = dict(question, doc_tokens=2, translated={"correct": False},
                    native={"correct": True, "reply": "yes"})
    pilot.write_rows(baseline, [original])
    encoder = MagicMock()
    encoder.hybrid = False
    encoder.encode.return_value.full.doc_tokens = 2
    encoder.answer_hf.return_value = [{"text": "yes"}]
    loader = MagicMock(return_value=(encoder, 0, None))
    monkeypatch.setattr(ev, "_encoder", loader)
    monkeypatch.setattr(ev, "runs", MagicMock())
    ev.suite_receiver.local(pilot.RUN.name, TARGET, state, {}, frozen_suite=suite,
                            native_run=reference.BASE, native_state_file=reference.STATE)
    loader.assert_called_once_with(pilot.RUN.name, TARGET, state)
    assert encoder.answer_hf.call_count == 1 and not encoder.answer_hf.call_args.kwargs["native"]
    result = list(pilot.read_rows(ev._suite_path(pilot.RUN.name, TARGET, state, suite)))
    scores = reference.comparison([question], {TARGET: ([original], result)}, candidate="longqa")
    assert scores["up_to_8192"]["macro"]["longqa_retention"] == 1.0
    result[0]["native"]["correct"] = False
    with pytest.raises(ValueError, match="Native reference"):
        reference.comparison([question], {TARGET: ([original], result)}, candidate="longqa")
