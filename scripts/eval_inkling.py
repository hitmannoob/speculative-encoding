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


def _encoder(run: str, receiver: str, state_file: str):
    """Inkling (loaded once per container) + the released translator for ``receiver`` with
    the trained Inkling weights, as a ``SpeculativeEncoder``."""

    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped
    from speculative_encoding import encode as E
    from speculative_encoding.api import SpeculativeEncoder

    source = looped.load_looped(INKLING_DIR, None, device="cuda", name=LOOPED)
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    folder = checkpoints.resolve("qwen3-14b", receiver).checkpoint
    translator = checkpoints.load_checkpoint(folder, sources=[], targets=[receiver])
    checkpoints.add_source(translator, LOOPED, source.source_geometry())
    saved = torch.load(Path("/runs") / run / state_file, map_location="cpu")
    checkpoints.load_source_state(translator, LOOPED, saved.get("source", saved))
    enc = SpeculativeEncoder(translator, LOOPED, receiver, device="cuda", level=0,
                             models={LOOPED: (source, tokenizer)})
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


def _tag(state_file: str) -> str:
    """``latest`` / ``source-inkling2-mini-step1000`` / ``state-step1500``: which weights."""

    return Path(state_file).stem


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


@app.local_entrypoint()
def check(receivers: str = "gemma3-12b,gemma4-12b"):
    for receiver in receivers.split(","):
        _save(f"receiver-check-{receiver}.json", receiver_check.remote(receiver))


@app.local_entrypoint()
def speed(run: str, receiver: str = "ministral3-8b", lengths: str = "8192,32768"):
    _save(f"eval-speed-{run}-{receiver}.json", speed_receiver.remote(run, receiver, lengths))
