"""Evaluate trained Inkling 2 Mini source weights through the library API, on Modal.

Everything goes through ``api.SpeculativeEncoder`` (the shipping path: the receiver's own
cache writer, hybrid receivers included), one RTX PRO 6000 per receiver:

    modal run --detach scripts/eval_inkling.py::qa --run ink-s2 --receivers ministral3-8b,qwen3-14b
    modal run --detach scripts/eval_inkling.py::speed --run ink-s2

* ``qa``: held-out HotpotQA (distractor) and SQuAD validation questions plus the sample
  contract; each receiver answers from Inkling's translated cache and from the document
  itself. Reports hit rate (the normalized gold answer appears in the reply), token F1 and
  retention (translated / native hit rate), with example answers.
* ``speed``: at 8k and 32k tokens, the receiver's own prefill of the document against
  translating Inkling's stored rows into its cache (the sender has already read it).

Reports go to ``/runs/<run>/eval-<name>.json`` on the runs volume and to ``runs/`` locally.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-inkling-eval")

GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
HERE = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "datasets",
                    "einops", "fla-core==0.6.0", "flash-linear-attention==0.6.0")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE / "speculative_encoding", "/root/speculative_encoding")
    .add_local_file(HERE / "examples" / "sample_document.txt", "/root/sample_document.txt")
)
weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]

CONTRACT = [
    ("Who signed the agreement for the Contractor?", "Tomasz Wierzbicki"),
    ("On what date does the agreement end?", "31 March 2027"),
    ("What is the monthly base fee?", "18,400"),
    ("Within how many minutes must a technician arrive when a station stops pumping?", "90"),
    ("What is the minimum public liability insurance per claim?", "5,000,000"),
    ("Which station receives an additional visit in the middle of each month in summer?",
     "Pelham Heights"),
]
LEVELS = ((6, True), (3, True), (0, True), (0, False))


def _questions(count: int, seed: int):
    """Held-out short-answer rows: half HotpotQA distractor validation, half SQuAD
    validation (never in the training data), plus the sample contract."""

    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    for index in rng.sample(range(len(hotpot)), count // 2):
        item = hotpot[index]
        document = "\n\n".join(f"{title}\n{''.join(sentences)}" for title, sentences in
                               zip(item["context"]["title"], item["context"]["sentences"]))
        rows.append({"source": "hotpotqa", "id": item["id"], "document": document,
                     "question": item["question"], "answer": item["answer"]})
    squad = load_dataset("rajpurkar/squad", split="validation")
    for index in rng.sample(range(len(squad)), count - count // 2):
        item = squad[index]
        rows.append({"source": "squad", "id": item["id"], "document": item["context"],
                     "question": item["question"], "answer": item["answers"]["text"][0]})
    contract = Path("/root/sample_document.txt").read_text()
    rows += [{"source": "contract", "id": f"contract-{i}", "document": contract,
              "question": q, "answer": a} for i, (q, a) in enumerate(CONTRACT)]
    return rows


def _encoder(run: str, receiver: str, state_file: str, ratios=()):
    """Inkling (loaded once per container) + the released translator for ``receiver`` with
    the trained Inkling weights, as a ``SpeculativeEncoder``. ``ratios``: also load the
    released 128x compressor for each ratio (its slot count follows the ratio)."""

    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped
    from speculative_encoding import encode as E
    from speculative_encoding.api import SpeculativeEncoder

    source = looped.load_looped(INKLING_DIR, None, device="cuda", name=LOOPED)
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    found = checkpoints.resolve("qwen3-14b", receiver, ratios=[128] if ratios else [])
    folder = found.checkpoint
    # The compressor reads the question through the receiver's own encoder input maps, so
    # with compression the receiver is loaded as a source too.
    translator = checkpoints.load_checkpoint(folder, sources=[receiver] if ratios else [],
                                             targets=[receiver])
    checkpoints.add_source(translator, LOOPED, source.source_geometry())
    saved = torch.load(Path("/runs") / run / state_file, map_location="cpu")
    checkpoints.load_source_state(translator, LOOPED, saved.get("source", saved))
    compressors = {float(r): found.compressors[128.0] for r in ratios}
    enc = SpeculativeEncoder(translator, LOOPED, receiver, device="cuda", level=0,
                             models={LOOPED: (source, tokenizer)}, compressors=compressors)
    hf_cache.commit()
    for level, compiled in LEVELS:
        try:
            E.set_executor(enc.translator, level, compiled)
            enc.level = enc.direction.level = level
            enc.encode("A short warm-up document about pumps.")
            return enc, f"{level}{'+compile' if compiled else ''}", saved.get("step")
        except Exception:  # noqa: BLE001 - next level
            continue
    raise RuntimeError("no fast-inference level runs")


def _translate_into_cache(enc, sample, rows, memory=None):
    """What ``encode`` does up to the receiver's cache (translation, the receiver's output
    head, its cache writer), without copying the cache to the host: the part that replaces
    the receiver's prefill. Full-attention receivers. ``memory``: the sender's stored
    encoder output (``encode_memory``), as in the paper's long-document timings: then only
    the decoder, the output head and the cache writer run."""

    import torch

    from speculative_encoding import encode as E
    from speculative_encoding import prompts as P
    from speculative_encoding import settings

    host = enc._host_rows(sample, rows)
    doc = P.document_tensors(sample, host, enc.reader, enc.device)
    states = E.decode_states(enc.direction, doc, enc.chunk, memory=memory)
    target, head = enc.target, enc.translator.head(enc.target_key)
    cache = target.native_prefix(torch.tensor(sample.target.header_ids, device=enc.device))
    doc_ids = torch.tensor(sample.target.doc_ids, device=enc.device)
    with torch.no_grad():
        for first in range(0, states.shape[0], enc.write_chunk):
            last = min(states.shape[0], first + enc.write_chunk)
            with settings.autocast(enc.device):
                hidden = head(states[first:last])
            cache, _ = target.write_prefix(doc_ids[first:last], hidden.to(target.dtype), cache,
                                           doc.target_positions[first:last])
    return cache


def _plain(report):
    text = json.dumps(report, indent=2, default=lambda v: v.item() if hasattr(v, "item")
                      else str(v))
    print(text, flush=True)
    return text


# One receiver at a time: evaluation holds one GPU.
@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=3 * 60 * 60,
              memory=131072, max_containers=1)
def qa_receiver(run: str, receiver: str, count: int = 100, seed: int = 1234,
                state_file: str = "latest.pt") -> str:
    import os

    from speculative_encoding import prompts as P

    # The receiver's bf16 cache self-check tolerance (library default 2e-2; the paper jobs ran
    # at 3e-2). On the RTX PRO 6000 Gemma 3 measures 3.1e-2 and Gemma 4 5.6e-2 in bf16 while
    # both pass in fp32 at 6e-7 / 2.4e-6 (receiver_check): recomputation noise, as the
    # catalog's rule requires before raising it.
    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")
    started = time.perf_counter()
    try:
        enc, level, step = _encoder(run, receiver, state_file)
    except Exception as error:  # noqa: BLE001 - reported (e.g. a receiver that will not load)
        return _plain({"job": "qa", "run": run, "receiver": receiver,
                       "error": f"{type(error).__name__}: {error}"[:600]})
    report = {"job": "qa", "run": run, "receiver": receiver, "step": step, "level": level,
              "hybrid": enc.hybrid, "by_source": {}, "examples": []}
    rows = _questions(count, seed)
    for row in rows:
        question = enc.question(row["question"], max_tokens=48)
        doc = enc.encode(row["document"], questions=[question])
        translated = enc.answer_hf(doc.full, [question])[0]["text"]
        native = enc.answer_hf(doc.full, [question], native=True)[0]["text"]
        stats = report["by_source"].setdefault(row["source"], {
            "n": 0, "translated_hit": 0, "native_hit": 0, "translated_f1": 0.0,
            "native_f1": 0.0})
        gold = P.normalize_text(row["answer"])
        stats["n"] += 1
        for arm, text in (("translated", translated), ("native", native)):
            stats[f"{arm}_hit"] += int(gold in P.normalize_text(text))
            stats[f"{arm}_f1"] += P.token_f1(text, row["answer"])
        if len(report["examples"]) < 12 and (row["source"] == "contract" or
                                             len(report["examples"]) % 3 == 0):
            report["examples"].append({"source": row["source"], "question": row["question"],
                                       "gold": row["answer"], "translated": translated[:240],
                                       "native": native[:240]})
    total = {"n": 0, "translated_hit": 0, "native_hit": 0}
    for stats in report["by_source"].values():
        for key in total:
            total[key] += stats[key]
        for arm in ("translated", "native"):
            stats[f"{arm}_f1"] = round(stats[f"{arm}_f1"] / stats["n"], 4)
    report["total"] = {**total,
                       "translated_rate": round(total["translated_hit"] / total["n"], 4),
                       "native_rate": round(total["native_hit"] / total["n"], 4),
                       "retention": round(total["translated_hit"] / max(1, total["native_hit"]),
                                          4)}
    report["seconds"] = round(time.perf_counter() - started, 1)
    text = _plain(report)
    Path(f"/runs/{run}/eval-qa-{_tag(state_file)}-{receiver}.json").write_text(text)
    runs.commit()
    return text


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=2 * 60 * 60,
              memory=196608)
def speed_receiver(run: str, receiver: str = "ministral3-8b", lengths: str = "8192,32768",
                   state_file: str = "latest.pt") -> str:
    """Receiver prefill vs translation from stored Inkling rows, after one warm-up each."""

    import torch
    from datasets import load_dataset

    enc, level, step = _encoder(run, receiver, state_file)
    enc.chunk = 8192  # translator tokens per call: bounded memory next to Inkling
    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                split="validation")["text"])
    target = enc.target
    report = {"job": "speed", "run": run, "receiver": receiver, "level": level, "rows": []}
    for tokens in map(int, lengths.split(",")):
        document = text[: tokens * 4]
        rows = enc.source_rows(document)  # the sender read it already: not timed below
        sample = enc._sample(document)
        ids = torch.tensor(sample.target.header_ids + sample.target.doc_ids, device="cuda")
        memory = enc.encode_memory(document, source_rows=rows).memory  # sender side, once
        timings = {}
        for name, run_once in (
                ("native_prefill_s", lambda: target.native_prefix(ids)),
                ("translate_s", lambda: _translate_into_cache(enc, sample, rows)),
                ("translate_from_memory_s",
                 lambda: _translate_into_cache(enc, sample, rows, memory))):
            run_once()  # warm-up (compilation, allocator)
            torch.cuda.synchronize()
            began = time.perf_counter()
            run_once()
            torch.cuda.synchronize()
            timings[name] = round(time.perf_counter() - began, 3)
        began = time.perf_counter()
        enc.source_rows(document)
        torch.cuda.synchronize()
        report["rows"].append({"target_tokens": len(sample.target.doc_ids), **timings,
                               "inkling_prefill_s": round(time.perf_counter() - began, 3),
                               "speedup": round(timings["native_prefill_s"]
                                                / timings["translate_s"], 2),
                               "speedup_from_memory": round(
                                   timings["native_prefill_s"]
                                   / timings["translate_from_memory_s"], 2)})
        del rows, memory
        torch.cuda.empty_cache()
    out = _plain(report)
    Path(f"/runs/{run}/eval-speed-{receiver}.json").write_text(out)
    runs.commit()
    return out


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=3 * 60 * 60,
              memory=196608, max_containers=2)
def compress_receiver(run: str, receiver: str, state_file: str, counts: dict,
                      ratios: tuple = (128.0, 32.0), seed: int = 2026) -> str:
    """Inkling as sender with the released query-conditioned compressor: each question answered
    from the native document, the full translated cache and each compressed cache. The
    compressor was trained at 128x; other ratios reuse its weights with more slots."""

    import os

    import torch

    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")  # see qa_receiver
    started = time.perf_counter()
    enc, level, step = _encoder(run, receiver, state_file, ratios=ratios)
    enc.chunk = 8192
    rows = _suite_rows(counts, seed)
    path = Path(f"/runs/{run}/compress-{_tag(state_file)}-{receiver}.jsonl")
    results = []
    with open(path, "w") as handle:
        for index, row in enumerate(rows):
            max_tokens = {"short": 32, "yesno": 8, "choice": 8}[row["grade"]]
            record = {"task": row["task"], "id": row["id"], "gold": row["gold"]}
            try:
                question = enc.question(row["question"], max_tokens=max_tokens)
                doc = enc.encode(row["document"], questions=[question], ratios=list(ratios))
                record["doc_tokens"] = doc.full.doc_tokens
                arms = [("native", doc.full, True), ("full", doc.full, False)]
                arms += [(f"c{r:g}", doc.compressed[(question.row_id, r)], False)
                         for r in ratios]
                for arm, item, native in arms:
                    text = enc.answer_hf(item, [question], native=native)[0]["text"]
                    record[arm] = {"reply": text.strip()[:160], **_grade(row, text)}
                    if arm.startswith("c"):
                        record[arm]["slots"] = item.meta["slots"]
                del doc
            except torch.OutOfMemoryError as error:
                record["skipped"] = f"OOM: {str(error)[:120]}"
                torch.cuda.empty_cache()
            results.append(record)
            handle.write(json.dumps(record) + "\n")
            if index % 20 == 19:
                handle.flush()
                runs.commit()
    arms = ["native", "full"] + [f"c{r:g}" for r in ratios]
    tasks = {}
    for result in results:
        t = tasks.setdefault(result["task"], {"n": 0, "skipped": 0, **{a: 0 for a in arms}})
        if result.get("skipped"):
            t["skipped"] += 1
            continue
        t["n"] += 1
        for arm in arms:
            t[arm] += result[arm]["correct"]
        for arm in arms[2:]:
            t.setdefault(f"{arm}_only_full", 0)
            t.setdefault(f"{arm}_only_compressed", 0)
            t[f"{arm}_only_full"] += result["full"]["correct"] and not result[arm]["correct"]
            t[f"{arm}_only_compressed"] += result[arm]["correct"] and not result["full"]["correct"]
            t.setdefault(f"{arm}_slots", 0)
            t[f"{arm}_slots"] += result[arm]["slots"]
        t.setdefault("doc_tokens", 0)
        t["doc_tokens"] += result["doc_tokens"]
    for t in tasks.values():
        if not t["n"]:
            continue
        t["doc_tokens"] = round(t["doc_tokens"] / t["n"])
        for arm in arms[2:]:
            t[f"{arm}_slots"] = round(t[f"{arm}_slots"] / t["n"])
            t[f"{arm}_vs_full"] = round(t[arm] / max(1, t["full"]), 4)
            t[f"{arm}_vs_native"] = round(t[arm] / max(1, t["native"]), 4)
            t[f"{arm}_mcnemar_p"] = round(_mcnemar(t[f"{arm}_only_full"],
                                                   t[f"{arm}_only_compressed"]), 4)
    runs.commit()
    report = {"job": "compress", "run": run, "receiver": receiver, "state": _tag(state_file),
              "ratios": list(ratios), "level": level, "tasks": tasks,
              "seconds": round(time.perf_counter() - started, 1)}
    text = _plain(report)
    Path(f"/runs/{run}/compress-{_tag(state_file)}-{receiver}.json").write_text(text)
    runs.commit()
    return text


# ---- The other direction: Inkling 2 Mini as the receiver -------------------------------------
# Senders (loaded one at a time on GPU 0) read each document; the translator with Inkling's
# trained receiver head writes Inkling's cache on GPU 1, and Inkling answers from it. Inkling's
# native answer (reading the document itself) is computed once per question and paired with
# every sender's translated answer. Same rows, instructions and strict grading as ``suite``.

RECEIVER_SUITE = {"hotpotqa": 50, "squad": 50, "boolq": 50, "race": 50, "quality": 30,
                  "long16k": 15}


@app.function(image=image, gpu=f"{GPU}:2", volumes=VOLUMES, secrets=SECRETS,
              timeout=6 * 60 * 60, memory=196608)
def receiver_suite(run: str = "recv-s2", state_file: str = "latest.pt",
                   senders: str = "qwen3-14b,ministral3-8b,qwen35-9b,ministral3-14b",
                   counts: dict | None = None, seed: int = 2026, max_minutes: float = 0) -> str:
    """``max_minutes``: stop starting new questions after this long (0: no limit)."""

    import os

    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped, settings
    from speculative_encoding import encode as E
    from speculative_encoding import models as se_models
    from speculative_encoding import prompts as P
    from speculative_encoding.looped_target import LoopedTarget
    from speculative_encoding.translator import fast_inference

    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")  # see qa_receiver
    started = time.perf_counter()
    senders = senders.split(",")
    source_device, device = torch.device("cuda:0"), torch.device("cuda:1")
    torch.cuda.set_device(device)
    receiver = LoopedTarget(looped.load_looped(INKLING_DIR, None, device=device, name=LOOPED,
                                               check=False).model, LOOPED, check=False, tail=4)
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    folder = checkpoints.resolve(senders[0], senders[-1]).checkpoint
    translator = checkpoints.load_checkpoint(folder, sources=senders, targets=[])
    checkpoints.add_target(translator, LOOPED, receiver.target_geometry(), state_init="random")
    saved = torch.load(Path("/runs") / run / state_file, map_location="cpu")
    checkpoints.load_target_state(translator, LOOPED, saved.get("target", saved))
    translator = translator.to(device).eval().requires_grad_(False)
    level = 0
    try:
        fast_inference.install(6)
        level = 6
    except Exception:  # noqa: BLE001 - eager reference path
        fast_inference.install(0)
    hf_cache.commit()
    eos = se_models.generation_config(receiver.model, 1)["eos_token_ids"]
    config = {**P.SERVING_CONFIG, "name": P.SERVING_ARM, "max_doc_tokens": 10 ** 7}
    rows = _suite_rows(counts or RECEIVER_SUITE, seed)
    path = Path(f"/runs/{run}/receiver-suite-{_tag(state_file)}.jsonl")
    natives, results = {}, []
    out = open(path, "w")
    timed_out = False
    for key in senders:
        sender, sender_tokenizer = se_models.load_model(key, device=source_device)
        for index, row in enumerate(rows):
            if max_minutes and time.perf_counter() - started > 60 * max_minutes:
                timed_out = True
                break
            record = {"sender": key, "task": row["task"], "id": row["id"], "gold": row["gold"]}
            max_tokens = {"short": 32, "yesno": 8, "choice": 8}[row["grade"]]
            try:
                chat = P.chat_row(row["task"], row["id"], row["document"],
                                  question=row["question"])
                sample = P.make_sample(chat, sender_tokenizer, tokenizer, kind="task",
                                       config=config)
                header = list(sample.target.header_ids)
                doc_ids = torch.tensor(sample.target.doc_ids, device=device)
                after = torch.tensor(sample.target.after_ids, device=device)
                start = len(header) + int(doc_ids.numel())
                with torch.no_grad():
                    if row["id"] not in natives:  # Inkling reading the document: once
                        cache = receiver.native_prefix(torch.tensor(
                            header + sample.target.doc_ids, device=device))
                        text = tokenizer.decode(receiver.greedy(
                            cache, after, start, max_new_tokens=max_tokens,
                            eos_token_ids=eos), skip_special_tokens=True)
                        natives[row["id"]] = {"reply": text.strip()[:200], **_grade(row, text)}
                        del cache
                    host = se_models.source_rows_host(sender, sample.source.header_ids,
                                                      sample.source.doc_ids, device)
                    doc = P.document_tensors(sample, host, receiver, device)
                    # The library's chunked translation (halo'd chunks, identical output),
                    # then Inkling's output head chunk by chunk.
                    states = E.decode_states(E.Direction(translator, key, LOOPED, level, False,
                                                         0), doc, 8192)
                    head = translator.head(LOOPED)
                    with settings.autocast(device):
                        hidden = torch.cat([head(states[i:i + 2048]).to(receiver.dtype)
                                            for i in range(0, states.shape[0], 2048)])
                    del states
                    cache, _ = receiver.write_prefix(
                        doc_ids, hidden,
                        receiver.native_prefix(torch.tensor(header, device=device)),
                        doc.target_positions)
                    text = tokenizer.decode(receiver.greedy(
                        cache, after, start, max_new_tokens=max_tokens, eos_token_ids=eos),
                        skip_special_tokens=True)
                    record["doc_tokens"] = int(doc_ids.numel())
                    record["translated"] = {"reply": text.strip()[:200], **_grade(row, text)}
                    record["native"] = natives[row["id"]]
                    del cache, hidden, doc, host
            except torch.OutOfMemoryError as error:
                record["skipped"] = f"OOM: {str(error)[:120]}"
                torch.cuda.empty_cache()
            results.append(record)
            out.write(json.dumps(record) + "\n")
            if index % 25 == 24:
                out.flush()
                runs.commit()
        del sender
        torch.cuda.empty_cache()
        out.flush()
        runs.commit()
        if timed_out:
            break
    out.close()
    by_sender = {}
    for record in results:
        by_sender.setdefault(record["sender"], []).append(record)
    report = {"job": "receiver_suite", "run": run, "state": _tag(state_file),
              "step": saved.get("step"), "level": level, "timed_out": timed_out,
              "senders": {key: _summary(items) for key, items in by_sender.items()},
              "seconds": round(time.perf_counter() - started, 1)}
    text = _plain(report)
    Path(f"/runs/{run}/receiver-suite-{_tag(state_file)}.json").write_text(text)
    runs.commit()
    return text


@app.function(image=image, volumes={"/hf": hf_cache}, timeout=30 * 60, cpu=4, memory=16384)
def suite_preview(counts: dict, seed: int = 2026) -> str:
    """CPU only: the graders on fixed replies, McNemar, and a few built rows per task."""

    checks = {
        "short_exact": _grade({"grade": "short", "gold": "Vince Staples"}, "Vince Staples."),
        "short_bold_extra": _grade({"grade": "short", "gold": "Vince Staples"},
                                   "**Vince Staples** released it"),
        "short_wrong": _grade({"grade": "short", "gold": "Vince Staples"}, "Kendrick Lamar"),
        "squad_alias": _grade({"grade": "short", "gold": "1889", "golds": ["1889"]}, "In 1889"),
        "yes_no": [_grade({"grade": "yesno", "gold": "no"}, t)["correct"]
                   for t in ("No.", "**Yes**, because", "no, it is not")],
        "choice": [_grade({"grade": "choice", "gold": "C", "letters": "ABCD"}, t)
                   for t in ("C", "**C)** Measure", "The answer is B", "A) is wrong; C")],
        "mcnemar": [_mcnemar(0, 0), _mcnemar(2, 4), _mcnemar(0, 10), _mcnemar(9, 1)],
    }
    rows = _suite_rows(counts, seed)
    hf_cache.commit()
    preview = [{"task": r["task"], "gold": r["gold"], "letters": r.get("letters"),
                "question_tail": r["question"][-160:], "document_chars": len(r["document"]),
                "evidence_at": r.get("evidence_at")} for r in rows]
    return _plain({"checks": checks, "rows": preview})


def _tag(state_file: str) -> str:
    """``latest`` / ``source-inkling2-mini-step1000`` / ``state-step1500``: which weights."""

    return Path(state_file).stem


# ---- The evaluation suite: paired per-question results, strict grading -------------------------
# Every question is answered twice by the same receiver, from Inkling's translated cache and from
# the document itself, so the two arms are paired. Instructions keep answers short so they can
# be graded strictly: SQuAD-style exact match / F1 for short answers, yes/no for BoolQ and the
# option letter for multiple choice. In distribution: HotpotQA and SQuAD validation (the
# training data used their train splits). Out of distribution (never trained on): BoolQ, RACE
# (high school) and QuALITY (~5k-token stories). Long: HotpotQA evidence placed at a random
# point inside WikiText filler of 16k or 32k tokens (training stopped at 8k).

SHORT = " Answer with just the answer, in a few words, with no explanation."
YESNO = " Answer with yes or no only."
CHOICE = " Reply with the letter of the correct option only."
LETTERS = "ABCDEFGH"
SUITE = {"hotpotqa": 100, "squad": 100, "boolq": 100, "race": 100, "quality": 60,
         "long16k": 30, "long32k": 25}


def _options(options):
    if isinstance(options, str):  # QuALITY stores the list as its repr
        import ast

        options = ast.literal_eval(options)
    return list(options)


def _hotpot_document(item):
    return "\n\n".join(f"{title}\n{''.join(sentences)}" for title, sentences in
                       zip(item["context"]["title"], item["context"]["sentences"]))


def _suite_rows(counts: dict, seed: int):
    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []

    def pick(data, count):
        return rng.sample(range(len(data)), min(count, len(data)))

    if counts.get("hotpotqa") or counts.get("long16k") or counts.get("long32k"):
        hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    if counts.get("hotpotqa"):
        for i in pick(hotpot, counts["hotpotqa"]):
            item = hotpot[i]
            rows.append({"task": "hotpotqa", "id": item["id"], "document": _hotpot_document(item),
                         "question": item["question"] + SHORT, "gold": item["answer"],
                         "grade": "short"})
    if counts.get("squad"):
        squad = load_dataset("rajpurkar/squad", split="validation")
        for i in pick(squad, counts["squad"]):
            item = squad[i]
            rows.append({"task": "squad", "id": item["id"], "document": item["context"],
                         "question": item["question"] + SHORT,
                         "gold": item["answers"]["text"][0],
                         "golds": list(item["answers"]["text"]), "grade": "short"})
    if counts.get("boolq"):
        boolq = load_dataset("google/boolq", split="validation")
        for i in pick(boolq, counts["boolq"]):
            item = boolq[i]
            question = item["question"].strip().capitalize().rstrip("?") + "?"
            rows.append({"task": "boolq", "id": f"boolq-{i}", "document": item["passage"],
                         "question": question + YESNO,
                         "gold": "yes" if item["answer"] else "no", "grade": "yesno"})
    for task, (name, config, split) in (("race", ("ehovy/race", "high", "test")),
                                        ("quality", ("emozilla/quality", None, "validation"))):
        if not counts.get(task):
            continue
        data = load_dataset(name, config, split=split) if config else load_dataset(name,
                                                                                    split=split)
        for i in pick(data, counts[task]):
            item = data[i]
            options = _options(item["options"])
            answer = item["answer"]
            gold = answer if isinstance(answer, str) and answer.isalpha() else LETTERS[int(answer)]
            listed = "\n".join(f"{LETTERS[k]}) {text}" for k, text in enumerate(options))
            # RACE's example_id names the article, shared by its questions: add the index.
            rows.append({"task": task, "id": f"{item.get('example_id', task)}-{i}",
                         "document": item["article"],
                         "question": f"{item['question']}\n\n{listed}\n\n{CHOICE.strip()}",
                         "gold": gold, "letters": LETTERS[:len(options)], "grade": "choice"})
    long_tasks = [(task, int(task[4:-1]) * 1024) for task in ("long16k", "long32k")
                  if counts.get(task)]
    if long_tasks:
        filler = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                      split="test")["text"])
        for task, tokens in long_tasks:
            for i in pick(hotpot, counts[task]):
                item = hotpot[i]
                evidence = _hotpot_document(item)
                budget = max(0, tokens * 4 - len(evidence))  # about four characters a token
                start = rng.randrange(0, max(1, len(filler) - budget))
                padding = filler[start:start + budget]
                cut = rng.randrange(0, max(1, len(padding)))
                cut = padding.rfind("\n", 0, cut) + 1
                document = padding[:cut] + "\n\n" + evidence + "\n\n" + padding[cut:]
                rows.append({"task": task, "id": f"{task}-{item['id']}", "document": document,
                             "question": item["question"] + SHORT, "gold": item["answer"],
                             "grade": "short", "evidence_at": round(cut / max(1, budget), 3)})
    return rows


def _grade(row, text):
    from speculative_encoding import prompts as P

    reply = text.strip()
    if row["grade"] == "short":
        golds = row.get("golds") or [row["gold"]]
        em = max(float(P.normalize_text(reply) == P.normalize_text(g)) for g in golds)
        f1 = max(P.token_f1(reply, g) for g in golds)
        return {"correct": bool(em or f1 >= 0.5), "em": em, "f1": round(f1, 4)}
    if row["grade"] == "yesno":
        words = P.normalize_text(reply).split()
        return {"correct": bool(words) and words[0] == row["gold"]}
    import re

    match = re.search(rf"\b([{row['letters']}])\b", reply.replace("*", ""))
    return {"correct": bool(match) and match.group(1) == row["gold"],
            "parsed": match.group(1) if match else None}


def _mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b and c discordant pairs."""

    import math

    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _summary(results):
    tasks = {}
    for result in results:
        if result.get("skipped"):
            tasks.setdefault(result["task"], {"skipped": 0})["skipped"] = (
                tasks.get(result["task"], {}).get("skipped", 0) + 1)
            continue
        t = tasks.setdefault(result["task"], {"skipped": 0})
        for key in ("n", "translated", "native", "both", "only_native", "only_translated"):
            t.setdefault(key, 0)
        tr, na = result["translated"]["correct"], result["native"]["correct"]
        t["n"] += 1
        t["translated"] += tr
        t["native"] += na
        t["both"] += tr and na
        t["only_native"] += na and not tr
        t["only_translated"] += tr and not na
        if "f1" in result["translated"]:
            t["translated_f1"] = t.get("translated_f1", 0.0) + result["translated"]["f1"]
            t["native_f1"] = t.get("native_f1", 0.0) + result["native"]["f1"]
    for t in tasks.values():
        if not t.get("n"):
            continue
        for arm in ("translated_f1", "native_f1"):
            if arm in t:
                t[arm] = round(t[arm] / t["n"], 4)
        t["translated_acc"] = round(t["translated"] / t["n"], 4)
        t["native_acc"] = round(t["native"] / t["n"], 4)
        t["retention"] = round(t["translated"] / max(1, t["native"]), 4)
        t["mcnemar_p"] = round(_mcnemar(t["only_native"], t["only_translated"]), 4)
    return tasks


def _suite_path(run, receiver, state_file, frozen_suite=""):
    if frozen_suite:
        suite = Path(frozen_suite)
        return suite.parent / f"{suite.stem}-{run}-{_tag(state_file)}-{receiver}.jsonl"
    return Path(f"/runs/{run}/suite-{_tag(state_file)}-{receiver}.jsonl")


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=4 * 60 * 60,
              memory=196608, max_containers=3)
def suite_receiver(run: str, receiver: str, state_file: str, counts: dict,
                   seed: int = 2026, frozen_suite: str = "", native_run: str = "",
                   native_state_file: str = "") -> str:
    """The suite for one receiver: per-question results appended to
    ``/runs/<run>/suite-<state>-<receiver>.jsonl`` (committed as it goes, so a stopped run
    keeps what it answered) and the summary returned. With a frozen suite, store
    results alongside it and optionally reuse a paired run's native answers."""

    import os

    import torch

    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")  # see qa_receiver
    started = time.perf_counter()
    reference = {}
    if frozen_suite:
        runs.reload()
        rows = [json.loads(line) for line in Path(frozen_suite).read_text().splitlines()]
        if native_run:
            native_path = _suite_path(native_run, receiver, native_state_file or state_file,
                                      frozen_suite)
            reference = {r["id"]: r for r in map(json.loads, native_path.read_text().splitlines())}
            if [(r["task"], r["id"], r["gold"]) for r in rows] != [
                    (r["task"], r["id"], r["gold"]) for r in reference.values()]:
                raise ValueError("Native run does not match the frozen suite")
    else:
        rows = _suite_rows(counts, seed)
    enc, level, step = _encoder(run, receiver, state_file)
    enc.chunk = 8192  # translator tokens per call: bounded memory beside Inkling at 32k
    path = _suite_path(run, receiver, state_file, frozen_suite)
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines()}
    results = [json.loads(line) for line in path.read_text().splitlines()] if done else []
    with open(path, "a") as handle:
        for index, row in enumerate(rows):
            if row["id"] in done:
                continue
            max_tokens = {"short": 32, "yesno": 8, "choice": 8}[row["grade"]]
            record = {"task": row["task"], "id": row["id"], "gold": row["gold"]}
            try:
                question = enc.question(row["question"], max_tokens=max_tokens)
                doc = enc.encode(row["document"], questions=[question])
                record["doc_tokens"] = doc.full.doc_tokens
                for arm, native in (("translated", False), ("native", True)):
                    if native and "native" in reference.get(row["id"], {}):
                        record[arm] = reference[row["id"]][arm]
                        continue
                    text = enc.answer_hf(doc.full, [question], native=native)[0]["text"]
                    record[arm] = {"reply": text.strip()[:200], **_grade(row, text)}
                del doc
            except torch.OutOfMemoryError as error:
                record["skipped"] = f"OOM: {str(error)[:120]}"
                torch.cuda.empty_cache()
            results.append(record)
            handle.write(json.dumps(record) + "\n")
            if index % 40 == 39:
                handle.flush()
                runs.commit()
    runs.commit()
    report = {"job": "suite", "run": run, "receiver": receiver, "state": _tag(state_file),
              "level": level, "hybrid": enc.hybrid, "tasks": _summary(results),
              "seconds": round(time.perf_counter() - started, 1)}
    if frozen_suite:
        report.update(frozen_suite=frozen_suite, native_run=native_run or run,
                      native_state=_tag(native_state_file or state_file))
    text = _plain(report)
    path.with_suffix(".json").write_text(text)
    runs.commit()
    return text


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60,
              memory=131072, max_containers=1)
def receiver_check(receiver: str) -> str:
    """The receiver's cache self-check in fp32 (exact path: ~1e-5) and twice in bf16 (the
    recomputation noise a bf16 tolerance has to cover), the catalog's rule for raising a
    bf16 tolerance."""

    import gc

    import torch

    from speculative_encoding import models as se_models
    from speculative_encoding.translator.hf import SelfCheckError

    report = {"job": "receiver_check", "receiver": receiver}
    for name, dtype in (("fp32", torch.float32), ("bf16_a", torch.bfloat16),
                        ("bf16_b", torch.bfloat16)):
        interface, _ = se_models.load_model(receiver, device="cuda", dtype=dtype, check=False)
        try:
            # A wide dtype checks at 1e-4; bf16 at a loose bound here, to measure its error.
            import os

            os.environ["UT_BF16_CACHE_TOLERANCE"] = "1.0"
            report[name] = interface.self_check()
        except SelfCheckError as error:
            report[name] = {"error": str(error)}
        del interface
        gc.collect()
        torch.cuda.empty_cache()
    return _plain(report)


def _save(name, text):
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    (out / name).write_text(text + "\n")


@app.local_entrypoint()
def qa(run: str, receivers: str = "ministral3-8b,qwen3-14b", count: int = 100,
       state_file: str = "latest.pt"):
    names = receivers.split(",")
    for receiver, text in zip(names, qa_receiver.starmap(
            [(run, receiver, count, 1234, state_file) for receiver in names])):
        _save(f"eval-qa-{run}-{_tag(state_file)}-{receiver}.json", text)


@app.function(image=image, volumes={"/runs": runs}, timeout=6 * 60 * 60, cpu=2, memory=4096)
def suite_orchestrate(run: str, state_file: str, receivers: str, counts: dict,
                      gpu: str = GPU) -> str:
    names = receivers.split(",")
    fn = suite_receiver.with_options(gpu=gpu)
    results = {}
    for receiver, text in zip(names, fn.starmap(
            [(run, receiver, state_file, counts) for receiver in names])):
        results[receiver] = json.loads(text)
    return json.dumps(results, indent=2)


@app.local_entrypoint()
def suite(run: str = "ink-s2", state_file: str = "state-step1500.pt",
          receivers: str = "ministral3-8b,qwen3-14b,qwen35-9b,gemma3-12b,ministral3-14b,gemma4-12b",
          tasks: str = "", gpu: str = GPU):
    """``tasks``: ``name=count,...`` to override ``SUITE`` (e.g. a quick ``squad=5,boolq=5``)."""

    counts = dict(SUITE)
    if tasks:
        counts = {name: int(count) for name, count in
                  (item.split("=") for item in tasks.split(","))}
    raw = suite_orchestrate.remote(run, state_file, receivers, counts, gpu)
    for receiver, payload in json.loads(raw).items():
        _save(f"suite-{run}-{_tag(state_file)}-{receiver}.json", json.dumps(payload, indent=2))


@app.local_entrypoint()
def compress(run: str = "ink-s2", state_file: str = "state-step1500.pt",
             receivers: str = "ministral3-8b,qwen3-14b", tasks: str = "quality=60,long16k=30"):
    counts = {name: int(count) for name, count in (item.split("=") for item in tasks.split(","))}
    names = receivers.split(",")
    for receiver, text in zip(names, compress_receiver.starmap(
            [(run, receiver, state_file, counts) for receiver in names])):
        _save(f"compress-{run}-{_tag(state_file)}-{receiver}.json", text)


@app.local_entrypoint()
def receiver(run: str = "recv-s2", state_file: str = "latest.pt",
             senders: str = "qwen3-14b,ministral3-8b,qwen35-9b,ministral3-14b",
             tasks: str = "", max_minutes: float = 0):
    """``tasks``: ``name=count,...`` to override ``RECEIVER_SUITE`` (a smoke run)."""

    counts = None
    if tasks:
        counts = {name: int(count) for name, count in
                  (item.split("=") for item in tasks.split(","))}
    _save(f"receiver-suite-{run}-{_tag(state_file)}.json",
          receiver_suite.remote(run, state_file, senders, counts, 2026, max_minutes))


@app.local_entrypoint()
def preview(tasks: str = "hotpotqa=1,squad=1,boolq=2,race=2,quality=2,long16k=1,long32k=1"):
    counts = {name: int(count) for name, count in (item.split("=") for item in tasks.split(","))}
    print(suite_preview.remote(counts))


@app.local_entrypoint()
def check(receivers: str = "gemma3-12b,gemma4-12b"):
    for receiver in receivers.split(","):
        _save(f"receiver-check-{receiver}.json", receiver_check.remote(receiver))


@app.local_entrypoint()
def speed(run: str, receiver: str = "ministral3-8b", lengths: str = "8192,32768"):
    _save(f"eval-speed-{run}-{receiver}.json", speed_receiver.remote(run, receiver, lengths))
