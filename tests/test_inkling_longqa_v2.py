"""CPU unit tests for scripts/longqa_inkling_v2.py (offline mining selection, pre-mined weighted
multi-question KL loss, OOM receiver-swap fallback, and RACE OOD isolation)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("modal")

from scripts import eval_inkling as ev
from scripts import longqa_inkling_v2 as v2
from speculative_encoding import prompts, training
from speculative_encoding.translator.model import UnifiedConfig, UnifiedTranslator
from test_looped import DOCUMENT, LOOPED, TARGET, tiny_qwen3


def test_race_is_never_loaded_in_v2_script():
    import ast

    tree = ast.parse(Path(v2.__file__).read_text())
    loaded = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "load_dataset":
            if node.args and isinstance(node.args[0], ast.Constant):
                loaded.append(node.args[0].value)
    assert loaded, "expected load_dataset calls"
    assert not any("race" in name.lower() for name in loaded), loaded
    assert "race" not in v2.CANDIDATE_POOL
    assert "race" not in v2.TRAIN_MIX


def test_formatters_match_eval_grader():
    q_item = {
        "question": "Why did Mara leave?",
        "options": "['She was late', 'It rained', 'The train stopped', 'No reason']",
        "answer": 2,
    }
    q = v2._format_quality_query(q_item, 7)
    assert q["gold"] == "C"
    assert q["grade"] == "choice"
    assert ev._grade(q, "C")["correct"]
    assert not ev._grade(q, "A")["correct"]

    b_item = {"question": "does water boil at 100c", "answer": True}
    b = v2._format_boolq_query(b_item, 3)
    assert b["gold"] == "yes"
    assert b["grade"] == "yesno"
    assert ev._grade(b, "Yes.")["correct"]
    assert not ev._grade(b, "No.")["correct"]


def test_select_training_set_prioritizes_failures_and_preserves_anchor():
    candidates = []
    mined = {}
    for kind in ("quality", "hard_hotpot_16k"):
        for i in range(10):
            doc_id = f"{kind}:{i}"
            q1 = {"id": f"{doc_id}-q1", "question": "Q1?", "gold": "A", "grade": "choice"}
            q2 = {"id": f"{doc_id}-q2", "question": "Q2?", "gold": "B", "grade": "choice"}
            candidates.append({"id": doc_id, "kind": kind, "queries": [q1, q2], "tokens": 5000})
            # First 4 docs have failures (doc 3 has llama31-8b + 2 total failures -> highest rank)
            if i < 4:
                fails = 2 if i == 3 else 1
                recv_f = {"llama31-8b": 1 if i == 3 else 0, "qwen3-14b": 1}
                qf = {
                    q1["id"]: {"qwen3-14b": True, "llama31-8b": i == 3},
                    q2["id"]: {"qwen3-14b": False, "llama31-8b": False},
                }
            else:
                fails = 0
                recv_f = {"llama31-8b": 0, "qwen3-14b": 0}
                qf = {q1["id"]: {"qwen3-14b": False}, q2["id"]: {"qwen3-14b": False}}
            mined[doc_id] = {
                "id": doc_id, "kind": kind, "checks": 4,
                "native_hits": 0 if i == 9 else 4,
                "translated_hits": 4 - fails, "failures": fails, "gained": 0,
                "receiver_failures": recv_f, "query_failures": qf,
            }

    mix = {"quality": 5, "hard_hotpot_16k": 5}
    selected, stats = v2.select_training_set(candidates, mined, mix, failure_share=0.60, seed=1)
    assert len(selected) == 10
    for kind in mix:
        assert stats[kind]["selected"] == 5
        assert stats[kind]["selected_with_failure"] == 3  # 60% of 5
        bucket_rows = [r for r in selected if r["kind"] == kind]
        fail_ids = {r["id"] for r in bucket_rows if r["mined_failures"] > 0}
        # Highest-priority failure doc (index 3, 2 failures + llama31-8b) must be chosen.
        assert f"{kind}:3" in fail_ids
        # Clean doc with 0 native hits (index 9) should not be chosen when clean native-hit docs exist.
        assert f"{kind}:9" not in {r["id"] for r in bucket_rows}
        top = next(r for r in bucket_rows if r["id"] == f"{kind}:3")
        assert top["queries"][0]["failed_on"]["llama31-8b"] is True
        assert top["queries"][1]["failed_on"]["llama31-8b"] is False


@pytest.fixture
def tiny_v2_trainer():
    torch.manual_seed(2)
    receiver, tokenizer = tiny_qwen3()
    trainer = object.__new__(v2.LongQAV2Trainer)
    trainer.torch, trainer.se_prompts, trainer.training = torch, prompts, training
    trainer.receivers, trainer.device, trainer.stage = {TARGET: (receiver, tokenizer)}, "cpu", 2
    trainer.source_tokenizer, trainer.config = tokenizer, prompts.SERVING_CONFIG
    translator = UnifiedTranslator(
        {TARGET: receiver.target_geometry()}, source_geometries={LOOPED: receiver.source_geometry()},
        config=UnifiedConfig(width=64, heads=4, ffn=128, experts=4, top_k=2, encoder_blocks=1,
                             decoder_blocks=2, window=8))
    with torch.no_grad():
        for p in translator.parameters():
            if p.dim() > 1 and not p.any():
                p.normal_(0.0, 0.05)
    trainer.translator = translator.eval()
    trainer.trainable = training.freeze_all_but_source(translator, LOOPED)
    trainer.targets, trainer.resident_receivers = [TARGET], True
    trainer._receivers_on_gpu = True
    trainer.optimizer = torch.optim.AdamW(trainer.trainable, lr=5e-6)
    trainer.schedule = dict(base=5e-6, warmup=2, steps=10, schedule="cosine")
    trainer.clip, trainer.step, trainer.docs_seen = 1.0, 0, 0
    trainer.step_checks, trainer.step_upweighted = 0, 0
    return trainer


def test_premined_weighted_loss_skips_greedy_and_matches_independent(monkeypatch, tiny_v2_trainer):
    trainer = tiny_v2_trainer
    receiver, _ = trainer.receivers[TARGET]
    questions = [
        {"id": "q1", "question": "Which year?", "gold": "2021", "grade": "short",
         "failed_on": {TARGET: False}},
        {"id": "q2", "question": "A) Mira or B) John?", "gold": "A", "grade": "choice",
         "letters": "AB", "failed_on": {TARGET: True}},
    ]
    row = {"id": "lease", "source": "longqa_v2", "kind": "quality", "document": DOCUMENT,
           "question": questions[0]["question"], "answer": questions[0]["gold"],
           "queries": questions}
    sample = trainer._build_samples(row)[TARGET]
    row["tokens"] = len(sample.source.doc_ids)
    source_rows = receiver.read_hidden_states(torch.tensor(
        sample.source.header_ids + sample.source.doc_ids))[len(sample.source.header_ids):]

    refs = []
    for q in questions:
        one = dict(row, question=q["question"], answer=q["gold"])
        single = trainer._build_samples(one)[TARGET]
        refs.append(v2.train.SingleGPUTrainer._document_loss(
            trainer, one, TARGET, single, source_rows))

    # Greedy generation must NEVER be called inside v2 training!
    monkeypatch.setattr(receiver, "greedy", MagicMock(side_effect=AssertionError("greedy called")))

    loss = trainer._document_loss(row, TARGET, sample, source_rows)
    assert trainer.step_checks == 2
    assert trainer.step_upweighted == 1
    torch.testing.assert_close(loss, (refs[0] + v2.FAILURE_WEIGHT * refs[1]) / 2,
                               atol=1e-5, rtol=1e-4)
    grads = torch.autograd.grad(loss, trainer.trainable)
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)
    assert not any(p.requires_grad for p in receiver.model.parameters())


def test_train_batch_oom_switches_to_swap_mode_and_retries(monkeypatch, tiny_v2_trainer):
    trainer = tiny_v2_trainer
    receiver, _ = trainer.receivers[TARGET]
    questions = [{"id": "q1", "question": "Which year?", "gold": "2021", "grade": "short",
                  "failed_on": {TARGET: True}}]
    row = {"id": "oom-doc", "source": "longqa_v2", "kind": "hard_hotpot_16k", "document": DOCUMENT,
           "question": questions[0]["question"], "answer": questions[0]["gold"],
           "queries": questions}
    samples = trainer._build_samples(row)
    row["tokens"] = len(samples[TARGET].source.doc_ids)
    source_rows = receiver.read_hidden_states(torch.tensor(
        samples[TARGET].source.header_ids + samples[TARGET].source.doc_ids))[
            len(samples[TARGET].source.header_ids):]

    real_loss = trainer._document_loss
    calls = {"n": 0}

    def flaky_loss(r, k, s, rg):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("simulated 16K resident OOM")
        return real_loss(r, k, s, rg)

    monkeypatch.setattr(trainer, "_document_loss", flaky_loss)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: 0)

    assert trainer.resident_receivers is True
    record = trainer.train_batch([(row, samples, source_rows)])
    assert calls["n"] == 2
    assert trainer.resident_receivers is False
    assert record["oom_fallback"] is True
    assert "skipped" not in record
    assert record["step"] == 1
    assert record["upweighted"] == 1


def test_checkpoints_resolve_inkling_both_directions(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import huggingface_hub
    from speculative_encoding import checkpoints

    fake_files = [
        SimpleNamespace(rfilename="translator/meta.json"),
        SimpleNamespace(rfilename="translator/encoder.pt"),
        SimpleNamespace(rfilename="translator/decoder.pt"),
        SimpleNamespace(rfilename="translator/adapter-qwen3-14b.pt"),
    ]

    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo_id, revision=None):
            assert repo_id == checkpoints.REPO_ID
            return SimpleNamespace(siblings=fake_files, sha="deadbeef")

    downloads = []

    def fake_download(repo_id, filename, **kwargs):
        downloads.append((repo_id, filename))
        out = tmp_path / repo_id.replace("/", "_") / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"ok")
        return str(out)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    # Inkling as sender -> qwen3-14b
    res_send = checkpoints.resolve("inkling2-mini", "qwen3-14b")
    assert "inkling2-mini" in res_send.extra_sources
    assert res_send.extra_targets == {}
    assert (checkpoints.INKLING_REPO_ID, "source-inkling2-mini.pt") in downloads
    assert (checkpoints.REPO_ID, "translator/adapter-qwen3-14b.pt") in downloads

    downloads.clear()
    # qwen3-14b -> Inkling as receiver
    res_recv = checkpoints.resolve("qwen3-14b", "inkling2-mini")
    assert res_recv.extra_sources == {}
    assert "inkling2-mini" in res_recv.extra_targets
    assert (checkpoints.INKLING_REPO_ID, "target-inkling2-mini.pt") in downloads
    assert (checkpoints.REPO_ID, "translator/meta.json") in downloads
    assert all("adapter-inkling2-mini" not in f for _, f in downloads)
