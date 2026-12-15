"""Long-context sender pilot. From the project root run each stage once on Modal.

    python -m scripts.longqa_inkling prepare
    python -m scripts.longqa_inkling train
    python -m scripts.longqa_inkling evaluate  # step 100 vs H200 step 625

Only training-split questions influence gradients. The original validation set and
grading are reused at each checkpoint. A 16K backward probe never steps the optimizer.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

from scripts import atlantic_inkling as reference
from scripts import eval_inkling as ev
from scripts import train_inkling as train
from scripts.atlantic_inkling import digest, key, norm, read_rows, write_rows

app = modal.App("inkling-longqa").include(ev.app)
ROOT = Path("/runs")
DATA = ROOT / "data-ink-longqa-v1"
RUN = ROOT / "ink-s2-longqa-v1"
INIT = ROOT / "ink-s2-long/source-inkling2-mini-step625.pt"
TARGETS = ("ministral3-8b", "qwen3-14b", "ministral3-14b")
SEED = 417
MIX = {"retrieval": 300, "bridge": 250, "distractor": 150, "choice": 100, "short": 200}
STEPS, BATCH, CHUNK, INTERVAL = 250, 4, 16, 50
MAX_DOC = 12288


def exclusions():
    ids, questions = set(), {norm(q) for q, _ in train.CONTRACT}
    for folder in ("data", "data-long", "data-atlantic-v1"):
        for split in ("eval", "train"):
            for r in read_rows(ROOT / folder / f"{split}.jsonl"):
                ids.add(key(r))
                questions.add(norm(r["question"]))
    for r in read_rows(ROOT / "data-atlantic-v1/questions.jsonl"):
        ids.add(key(r))
        questions.add(norm(r["question"].split("\n")[0].removesuffix(ev.SHORT)))
    for folder in ("ink-s2", "ink-s2-long", "recv-s2"):
        for path in (ROOT / folder).glob("*suite-*.jsonl"):
            ids.update(key(r) for r in read_rows(path))
    return ids, questions


def answer_type(text):
    if re.fullmatch(r"[12]\d{3}", text):
        return "year"
    if any(c.isdigit() for c in text):
        return "quantity"
    return "name" if text[0].isupper() else "phrase"


def evidence_pairs(rng, blocked_ids, blocked_questions):
    """Draw two distinct questions, never taking texts or labels from validation."""
    from datasets import load_dataset

    squad = load_dataset("rajpurkar/squad", split="train")
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    groups, options = defaultdict(list), defaultdict(list)
    used, contexts = set(blocked_questions), set()
    for i in rng.sample(range(len(squad)), len(squad)):
        r = squad[i]
        a = r["answers"]["text"][0].strip()
        q = norm(r["question"])
        if (r["id"] in blocked_ids or q in used or not 2 <= len(a) <= 60
                or norm(a) in {"a", "an", "the", ""} or a not in r["context"]
                or len(r["context"]) > 2800 or f" {norm(a)} " in f" {q} "):
            continue
        kind = answer_type(a)
        options[kind].append(a)
        groups[r["title"], kind].append((r, a))

    def short(r, a):
        return {"id": r["id"], "question": r["question"].strip() + ev.SHORT, "gold": a,
                "grade": "short"}

    def take(item):
        r, a = item
        used.add(norm(r["question"]))
        contexts.add(r["context"])
        return short(r, a)

    def available(item):
        r, a = item
        return norm(r["question"]) not in used and r["context"] not in contexts

    # Same article, similar answers, different paragraphs. The other paragraph
    # supplies a plausible wrong answer, without changing any of the facts.
    left = MIX["distractor"]
    titles = list(groups)
    rng.shuffle(titles)
    for title in titles:
        if not left:
            break
        pool = groups[title]
        for first in pool:
            if not available(first):
                continue
            r, a = first
            second = next((p for p in pool if available(p) and p[0]["context"] != r["context"]
                           and norm(p[0]["question"]) != norm(r["question"])
                           and norm(a) not in norm(p[0]["context"])
                           and norm(p[1]) not in norm(r["context"])), None)
            if second:
                yield "distractor", [take(first), take(second)], [r["context"], second[0]["context"]]
                left -= 1
                break
    if left:
        raise ValueError(f"Missing {left} distractor pairs")

    pool = [item for group in groups.values() for item in group]
    rng.shuffle(pool)
    items = (item for item in pool if available(item))
    for kind, count in (("choice", MIX["choice"]), ("retrieval", MIX["retrieval"]),
                        ("short", MIX["short"] // 2), ("probe", 1)):
        for _ in range(count):
            queries, texts = [], []
            for _ in range(2):
                item = next(items)
                r, a = item
                q = take(item)
                if kind == "choice":
                    choices = [a]
                    for alt in rng.sample(options[answer_type(a)], 100):
                        if norm(alt) not in norm(r["context"]) and norm(alt) not in map(norm, choices):
                            choices.append(alt)
                        if len(choices) == 4:
                            break
                    if len(choices) != 4:
                        raise ValueError(r["id"])
                    rng.shuffle(choices)
                    listing = "\n".join(f"{c}) {v}" for c, v in zip("ABCD", choices))
                    q.update(question=f"{r['question'].strip()}\n\n{listing}\n\n{ev.CHOICE.strip()}",
                             gold="ABCD"[choices.index(a)], grade="choice", letters="ABCD")
                queries.append(q)
                texts.append(r["context"])
            yield kind, queries, texts

    # Keep the two actual supporting pages of each bridge question. Interleave
    # two questions' pages so that each requires information from distant places.
    def bridges():
        for i in rng.sample(range(len(hotpot)), len(hotpot)):
            r = hotpot[i]
            a = r["answer"].strip()
            if (r["type"] != "bridge" or r["id"] in blocked_ids or norm(r["question"]) in used
                    or not 2 <= len(a) <= 65 or norm(a) in {"yes", "no", "a", "an", "the", ""}):
                continue
            titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
            pages = dict(zip(r["context"]["title"], r["context"]["sentences"]))
            if len(titles) != 2 or not all(t in pages for t in titles):
                continue
            texts = [t + "\n" + "".join(pages[t]) for t in titles]
            if (not any(norm(a) in norm(text) for text in texts) or any(t in contexts for t in texts)
                    or sum(map(len, texts)) > 3500):
                continue
            used.add(norm(r["question"]))
            contexts.update(texts)
            rng.shuffle(texts)
            yield short(r, a), texts

    pairs = bridges()
    for i in range(MIX["bridge"] + MIX["short"] // 2):
        q, a = next(pairs)
        r, b = next(pairs)
        yield ("bridge" if i < MIX["bridge"] else "short"), [q, r], [a[0], b[0], a[1], b[1]]


def pack(blocks, target, tok, filler, rng):
    """Use actual Inkling token counts. Insert only at paragraph boundaries."""
    if not target:
        return "\n\n".join(blocks)
    need = target - sum(len(tok.encode(b, add_special_tokens=False)) for b in blocks)
    if need <= 0:
        raise ValueError("Evidence exceeds document budget")
    start = rng.randrange(len(filler) - need)
    padding = tok.decode(filler[start:start + need])
    step = len(padding) / len(blocks)
    parts, last = [], 0
    for i, block in enumerate(blocks):
        pos = int(step * (i + rng.uniform(0.12, 0.88)))
        cut = padding.find("\n", pos, pos + 300)
        if cut == -1:
            cut = padding.find(" ", pos)
        cut = max(last, cut)
        parts.extend((padding[last:cut], block))
        last = cut
    return "\n\n".join(parts + [padding[last:]])


@app.function(image=train.image, volumes=train.VOLUMES, secrets=train.SECRETS, cpu=4,
              memory=24576, timeout=3600)
def prepare():
    from transformers import AutoTokenizer

    if (DATA / "manifest.json").exists() or RUN.exists():
        raise FileExistsError(DATA)
    tok = AutoTokenizer.from_pretrained(train.INKLING_DIR)
    rng = random.Random(SEED)
    data = ROOT / "data-long"
    blocked_ids, blocked_questions = exclusions()
    print("Excluded IDs and question texts", len(blocked_ids), len(blocked_questions), flush=True)
    filler = []
    for r in read_rows(data / "train.jsonl"):
        if r["source"] == "wikitext":
            filler.extend(tok.encode(r["document"] + "\n\n", add_special_tokens=False))
    rows, ids, questions = [], set(), set()
    probe = None
    for kind, qs, blocks in evidence_pairs(rng, blocked_ids, blocked_questions):
        for q in qs:
            text = norm(q["question"].split("\n\n")[0].removesuffix(ev.SHORT))
            if (q["id"] in ids or q["id"] in blocked_ids
                    or text in questions or text in blocked_questions):
                raise ValueError(f"Repeated or held-out question {q['id']}")
            ids.add(q["id"])
            questions.add(text)
        target = 0 if kind == "short" else rng.randint(4352, MAX_DOC - 256)
        if kind == "probe":
            target = 16512
        doc = pack(blocks, target, tok, filler, rng).strip()
        tokens = tok.encode(doc, add_special_tokens=False)
        if kind == "probe":
            doc = tok.decode(tokens[:16384])
            tokens = tok.encode(doc, add_special_tokens=False)
        if not all(b.strip() in doc for b in blocks):
            raise ValueError("Lost evidence")
        if kind not in {"probe", "short"} and not 4096 <= len(tokens) <= MAX_DOC:
            raise ValueError((kind, len(tokens)))
        if kind == "short" and len(tokens) >= 4096:
            raise ValueError("Short example too long")
        row = {"source": "longqa", "id": kind + ":" + qs[0]["id"], "document": doc,
               "kind": kind, "queries": qs, "tokens": len(tokens),
               "question": qs[0]["question"], "answer": qs[0]["gold"]}
        if kind == "probe":
            probe = row
        else:
            rows.append(row)
        if len(rows) % 200 == 0:
            print("Built", len(rows), "documents", flush=True)
    counts = Counter(r["kind"] for r in rows)
    if (counts != MIX or len(rows) != STEPS * BATCH or not probe or probe["tokens"] != 16384
            or len(ids) != 2 * (len(rows) + 1)):
        raise ValueError((counts, len(ids), probe and probe["tokens"]))
    rng.shuffle(rows)
    DATA.mkdir(exist_ok=True)
    write_rows(DATA / "train.jsonl", rows)
    write_rows(DATA / "probe.jsonl", [probe])
    shutil.copyfile(data / "eval.jsonl", DATA / "eval.jsonl")
    lengths = [r["tokens"] for r in rows if r["kind"] != "short"]
    manifest = {"seed": SEED, "mix": counts, "questions": len(rows) * 2,
                "long_min": min(lengths), "long_max": max(lengths), "over_8192": sum(
                    n > 8192 for n in lengths), "probe_tokens": probe["tokens"],
                "init": str(INIT), "init_sha256": digest(INIT),
                "sha256": {p.name: digest(p) for p in DATA.glob("*.jsonl")}}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    train.runs.commit()
    return manifest


def failure_weight(native, translated):
    return 3 if native and not translated else 1


class LongQATrainer(train.SingleGPUTrainer):
    """One translated prefix per document/receiver, two independent continuations."""

    def _document_loss(self, row, key, sample, rows_gpu):
        from speculative_encoding.models import generation_config
        from speculative_encoding.translator import copy_cache

        torch, prompts = self.torch, self.se_prompts
        interface, tokenizer = self.receivers[key]
        if len(sample.source.doc_ids) != row["tokens"]:
            raise ValueError(f"Source truncated or retokenized: {row['id']}")
        target = sample.target
        header = target.header_ids
        device = self.device
        doc_ids = torch.tensor(target.doc_ids, device=device)
        doc = prompts.document_tensors(sample, rows_gpu, interface, device)
        header_cache = interface.native_prefix(torch.tensor(header, device=device))
        prepared = self.training.Prepared(key, doc, header, doc_ids, header_cache)
        hidden = self.training.translate(self.translator, train.LOOPED, prepared, interface)
        translated, _ = interface.write_prefix(doc_ids, hidden, header_cache, doc.target_positions)
        native = interface.native_prefix(torch.tensor(header + target.doc_ids, device=device))
        start = len(header) + len(target.doc_ids)
        eos = generation_config(interface.model)["eos_token_ids"]
        losses = []
        for q in row["queries"]:
            chat = prompts.chat_row("longqa", q["id"], "", question=q["question"], target=q["gold"])
            rendered = prompts.render(tokenizer, chat, include_document=False)
            if rendered.header_ids != header or not rendered.after_ids or not rendered.target_ids:
                raise ValueError(f"Unexpected question layout: {q['id']}")
            after = torch.tensor(rendered.after_ids, device=device)
            ids = torch.tensor(rendered.continuation_ids, device=device)
            positions = torch.arange(start, start + len(ids), device=device)
            first = len(after) - 1

            def answer_logprobs(prefix):
                out = interface.forward(ids, positions, copy_cache(prefix))
                logits = interface.logits(out[first:first + len(rendered.target_ids)])
                return logits.float().log_softmax(-1)

            def correct(prefix):
                reply = interface.greedy(copy_cache(prefix), after, start,
                                         max_new_tokens=8 if q["grade"] == "choice" else 32,
                                         eos_token_ids=eos)
                return ev._grade(q, tokenizer.decode(reply, skip_special_tokens=True))["correct"]

            # Never use teacher-forced answers for failure detection. Generation
            # consumes a cache, so isolate all four continuations from one another.
            with torch.no_grad():
                hit, sent = correct(native), correct(translated)
                teacher = answer_logprobs(native)
            weight = failure_weight(hit, sent)
            self.mined.append({"id": q["id"], "kind": row["kind"], "receiver": key,
                               "native": hit, "translated": sent, "weight": weight})
            student = answer_logprobs(translated)
            kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
            losses.append(weight * kl)
        return torch.stack(losses).mean()


def validation(trainer, held_out, handle):
    result = trainer.evaluate(held_out, record_pairs=True)
    pairs = result.pop("pairs")
    for long in (False, True):
        subset = [p for p in pairs if p["long"] == long]
        if len(subset) != len(TARGETS) * (20 if long else 26):
            raise ValueError("Incomplete paired evaluation")
        result["long_counts" if long else "short_counts"] = {
            "n": len(subset), "native": sum(p["native"] for p in subset),
            "translated": sum(p["translated"] for p in subset),
            "lost": sum(p["native"] and not p["translated"] for p in subset),
            "gained": sum(p["translated"] and not p["native"] for p in subset)}
    write_rows(RUN / f"eval-pairs-step{trainer.step}.jsonl", pairs)
    train._log(handle, result)
    train.runs.commit()


def probe_16k(trainer):
    """Only after training. No parameter update, no reuse of graded examples."""
    torch = trainer.torch
    trainer.config["max_doc_tokens"] = 16384
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.mined = []
    tested = []
    try:
        (row, samples, rows), = trainer.extract_source_rows(list(read_rows(DATA / "probe.jsonl")))
        trainer.load_receivers_to_gpu()
        for key in TARGETS:
            loss = trainer._document_loss(row, key, samples[key], rows.to(trainer.device))
            grads = torch.autograd.grad(loss, trainer.trainable)
            if not all(torch.isfinite(g).all().item() for g in grads):
                raise ValueError("Non-finite gradient in 16K probe")
            tested.append(key)
            del loss, grads
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
    return {"source_tokens": 16384, "backward_ok": tested, "fits": tested == list(TARGETS),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def verify_inputs():
    spec = json.loads((DATA / "manifest.json").read_text())
    if (spec["mix"] != MIX or digest(INIT) != spec["init_sha256"]
            or digest(ROOT / "data-long/eval.jsonl") != spec["sha256"]["eval.jsonl"]):
        raise ValueError("Baseline, mix or validation set changed")
    for name, expected in spec["sha256"].items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Unexpected data: {name}")
    rows = list(read_rows(DATA / "train.jsonl"))
    if (len(rows) != STEPS * BATCH or Counter(r["kind"] for r in rows) != MIX
            or any(len(r["queries"]) != 2 for r in rows)):
        raise ValueError("Invalid pilot training set")
    return spec, rows


@app.function(image=train.image, gpu="B200", volumes=train.VOLUMES, secrets=train.SECRETS,
              timeout=24 * 3600, memory=262144, scaledown_window=10, max_containers=1)
def pilot(resume: bool = False):
    import torch

    spec, rows = verify_inputs()
    held_out = list(read_rows(DATA / "eval.jsonl"))
    config = {"name": RUN.name, "stage": 2, "init": str(INIT), "data_dir": str(DATA),
              "targets": list(TARGETS), "steps": STEPS, "lr": 5e-6, "warmup": 10,
              "batch_size": BATCH, "source_chunk": CHUNK, "max_doc_tokens": MAX_DOC,
              "eval_every": INTERVAL, "schedule": "constant", "manifest": spec}
    if resume:
        if json.loads((RUN / "config.json").read_text()) != config:
            raise ValueError("Resume settings mismatch")
    else:
        RUN.mkdir()
        (RUN / "config.json").write_text(json.dumps(config, indent=2))
        train.runs.commit()
    print("Loading sender", spec["init_sha256"], "on", torch.cuda.get_device_name(), flush=True)
    trainer = LongQATrainer(
        TARGETS, stage=2, lr=config["lr"], warmup=config["warmup"], steps=STEPS,
        schedule=config["schedule"], weight_decay=1e-3, clip=1.,
        init_state=torch.load(INIT, map_location="cpu", weights_only=True),
        max_doc_tokens=MAX_DOC, batch_size=BATCH, source_chunk=CHUNK)
    if resume:
        trainer.resume(RUN)
    params = sum(p.numel() for p in trainer.trainable)
    if params != 86854656 or trainer.docs_seen != trainer.step * BATCH:
        raise ValueError("Unexpected sender parameters or training cursor")
    with (RUN / "log.jsonl").open("a") as handle:
        train._log(handle, {"start": True, **config, "gpu": torch.cuda.get_device_name(),
                            "trainable": params, "resumed_at": trainer.step if resume else None})
        train.runs.commit()
        if trainer.step and not (RUN / f"eval-pairs-step{trainer.step}.jsonl").exists():
            validation(trainer, held_out, handle)
        # The untouched parent already has a step-625 validation on the same rows.
        # End chunks at checkpoints so that resumptions use exactly the same documents.
        mined = []
        while trainer.step < STEPS:
            pos = trainer.docs_seen
            count = min(CHUNK, (INTERVAL - trainer.step % INTERVAL) * BATCH, len(rows) - pos)
            start = time.perf_counter()
            items = trainer.extract_source_rows(rows[pos:pos + count])
            if count <= 0 or len(items) != count:
                raise ValueError("Missing training examples")
            train._log(handle, {"source_chunk": len(items), "at_step": trainer.step,
                                "source_seconds": round(time.perf_counter() - start, 2)})
            for i in range(0, count, BATCH):
                trainer.mined = []
                record = trainer.train_batch(items[i:i + BATCH])
                if (not record or record.get("skipped") or len(trainer.mined) != BATCH*2*len(TARGETS)
                        or not torch.isfinite(torch.tensor(record["grad_norm"])).item()):
                    raise RuntimeError(f"Invalid training step: {record}")
                record.update(checks=len(trainer.mined),
                              upweighted=sum(r["weight"] > 1 for r in trainer.mined))
                mined.extend(dict(r, step=trainer.step) for r in trainer.mined)
                train._log(handle, record)
            del items
            if trainer.step % INTERVAL == 0:
                write_rows(RUN / f"train-pairs-step{trainer.step}.jsonl", mined)
                mined.clear()
                trainer.save(RUN, snapshot=True)
                validation(trainer, held_out, handle)
        print("Training complete, testing a 16K document without optimizer updates", flush=True)
        result = {"done": True, "step": trainer.step, "docs": trainer.docs_seen,
                  "probe": probe_16k(trainer)}
        train._log(handle, result)
    train.runs.commit()
    return result


@app.function(image=train.image, volumes={"/runs": train.runs}, cpu=0.25, memory=2048,
              timeout=6 * 3600, max_containers=1)
def evaluate():
    """Pair the selected pilot snapshot with the original seven-receiver benchmark."""
    state = "source-inkling2-mini-step100.pt"
    suite = reference.DATA / "questions.jsonl"
    report_path = RUN / "comparison-step100.json"
    progress = RUN / "evaluation-step100.json"
    previous = json.loads((reference.DATA / "comparison.json").read_text())
    parent = previous["checkpoints"][reference.BASE]
    fingerprint = {"state": state, "sha256": digest(RUN / state),
                   "suite_sha256": digest(suite), "baseline_sha256": digest(INIT)}
    if (fingerprint["suite_sha256"] != previous["manifest"]["sha256"][suite.name]
            or fingerprint["baseline_sha256"] != parent["sha256"]
            or parent["snapshot"] != INIT.name or INIT.parent.name != reference.BASE):
        raise ValueError("Baseline or held-out suite changed")
    questions = list(read_rows(suite))
    if Counter(q["task"] for q in questions) != ev.RECEIVER_SUITE:
        raise ValueError("Unexpected evaluation task counts")
    calls = {}
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["inputs"] != fingerprint:
            raise ValueError("Existing evaluation used different inputs")
        calls = saved["calls"]
    if report_path.exists():
        return json.loads(report_path.read_text())

    def persist(phase):
        progress.write_text(json.dumps({"phase": phase, "inputs": fingerprint,
                                        "calls": calls}, indent=2))
        train.runs.commit()

    def path(peer, baseline=False):
        return ev._suite_path(reference.BASE if baseline else RUN.name, peer,
                              INIT.name if baseline else state, str(suite))

    baseline = {peer: list(read_rows(path(peer, True))) for peer in reference.PEERS}
    # Check every native answer and question identity before requesting GPUs.
    expected = [(q["task"], q["id"], q["gold"]) for q in questions]
    for peer, rows in baseline.items():
        if ([(r["task"], r["id"], r["gold"]) for r in rows] != expected
                or any("native" not in r or r.get("skipped") for r in rows)):
            raise ValueError(f"Incomplete baseline for {peer}")
    evaluator = ev.suite_receiver.with_options(gpu="H200", max_containers=len(baseline),
                                               scaledown_window=5)
    for peer in baseline:
        if peer not in calls and not path(peer).with_suffix(".json").exists():
            call = evaluator.spawn(RUN.name, peer, state, {}, frozen_suite=str(suite),
                                   native_run=reference.BASE, native_state_file=INIT.name)
            calls[peer] = call.object_id
            persist("evaluating")
            print(peer, call.object_id, flush=True)
    for peer, call_id in list(calls.items()):
        try:
            modal.FunctionCall.from_id(call_id).get()
        except Exception:
            del calls[peer]
            persist("failed")
            raise
    train.runs.reload()
    results = {peer: (rows, list(read_rows(path(peer)))) for peer, rows in baseline.items()}
    report = reference.comparison(questions, results, candidate="longqa")
    report.update(inputs=fingerprint, baseline=reference.BASE, run=RUN.name)
    report_path.write_text(json.dumps(report, indent=2))
    persist("complete")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "resume", "evaluate"])
    args = parser.parse_args()
    with app.run(detach=True):
        if args.stage == "evaluate":
            job = evaluate.spawn()
        elif args.stage == "prepare":
            job = prepare.spawn()
        else:
            job = pilot.spawn(resume=args.stage == "resume")
        print(app.app_id, job.object_id, flush=True)
