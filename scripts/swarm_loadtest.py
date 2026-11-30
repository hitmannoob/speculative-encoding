"""Swarm load test: one reader (Inkling 2 Mini) hands long contexts to several agents. Is the
translated handoff cheaper in GPU-seconds than handing over the text?

    modal deploy scripts/swarm_loadtest.py
    python scripts/swarm_loadtest.py swarm-1            # spawns ``orchestrate``; returns at once

Long runs go through the deployed app's ``orchestrate`` (spawned server side), so a dropped
local client cannot cancel them; results land in ``/runs/swarm/<name>/summary.json``.

Workload: documents of 8k, 16k and 32k tokens (WikiText filler with several HotpotQA evidence
sets placed at random), each with one question per evidence set, for each receiver agent.

1. ``encode_workload`` (2 GPUs, HF, Torch 2.11 + transformers 5.24 for Inkling):
   * GPU 0, sender side, once per document and shared by every receiver: Inkling reads the
     document and the translator's encoder turns its streams into the stored memory. Timed,
     but the same in both arms (the reader reads the context either way).
   * GPU 1, receiver side, per receiver and document: translator decode + the receiver's
     output head + its cache writer, from the stored memory. **Timed: the extra GPU cost of a
     translated handoff.** The translated prefix is saved for vLLM.
2. ``serve_receiver`` (1 GPU each, vLLM 0.24 from the repo's lock file): ``swarm_serve.py``
   answers every question in both arms, batched, prefix caching on, timed and graded.
3. The report: GPU-seconds per handoff (one receiver taking over one document) per arm and
   length, and accuracy per arm.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-swarm")
GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
HERE = Path(__file__).resolve().parent.parent
SHORT = " Answer with just the answer, in a few words, with no explanation."
LEVELS = ((6, True), (3, True), (0, True), (0, False))

encode_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "datasets")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE / "speculative_encoding", "/root/speculative_encoding")
)
# The repo's own vLLM environment (uv.lock: Torch 2.11, transformers 5.23, vLLM 0.24) with its
# transformers compatibility patch, as examples/baseten_run.sh builds it.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("uv==0.12.1")
    .add_local_file(HERE / "pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(HERE / "uv.lock", "/repo/uv.lock", copy=True)
    .add_local_file(HERE / "README.md", "/repo/README.md", copy=True)
    .add_local_dir(HERE / "speculative_encoding", "/repo/speculative_encoding", copy=True)
    .run_commands(
        "cd /repo && uv sync --frozen --extra vllm --extra fast",
        "cd /repo && uv run python -m speculative_encoding.serving.transformers_compat --install",
        "cd /repo && uv run python -m speculative_encoding.serving.transformers_compat --check")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
          # FlashInfer's sampler JIT-compiles a CUDA kernel and this slim image has no nvcc;
          # vLLM's PyTorch sampler gives the same greedy tokens.
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "scripts" / "swarm_serve.py", "/repo/scripts/swarm_serve.py")
)
weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _documents(lengths, per_length, questions, seed):
    """``[(name, text, [(question, gold), ...])]``: WikiText filler of about ``length`` tokens
    with ``questions`` HotpotQA evidence sets at random places, plus one short warm-up."""

    from datasets import load_dataset

    rng = random.Random(seed)
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    filler = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                  split="test")["text"])
    picks = iter(rng.sample(range(len(hotpot)), (len(lengths) * per_length + 1) * questions))

    def evidence():
        item = hotpot[next(picks)]
        text = "\n\n".join(f"{t}\n{''.join(s)}" for t, s in
                           zip(item["context"]["title"], item["context"]["sentences"]))
        return text, (item["question"] + SHORT, item["answer"])

    docs = []
    for name, tokens in [("W-0", 2048)] + [(f"L{n}-d{i}", n) for n in lengths
                                           for i in range(per_length)]:
        blocks = [evidence() for _ in range(questions)]
        budget = max(0, tokens * 4 - sum(len(b[0]) for b in blocks))
        start = rng.randrange(0, max(1, len(filler) - budget))
        padding = filler[start:start + budget]
        cuts = sorted(rng.randrange(0, max(1, len(padding))) for _ in blocks)
        parts, last = [], 0
        for cut, (text, _) in zip(cuts, blocks):
            cut = padding.rfind("\n", 0, cut) + 1 if cut else 0
            parts += [padding[last:cut], "\n\n" + text + "\n\n"]
            last = cut
        parts.append(padding[last:])
        docs.append((name, "".join(parts), [b[1] for b in blocks]))
    return docs


@app.function(image=encode_image, gpu=f"{GPU}:2", volumes=VOLUMES, secrets=SECRETS,
              timeout=4 * 60 * 60, memory=262144)
def encode_workload(name: str, lengths: str = "8192,16384,32768", per_length: int = 4,
                    questions: int = 4, receivers: str = "ministral3-8b,qwen3-14b",
                    inkling_state: str = "ink-s2/state-step1500.pt", seed: int = 7,
                    ratios: str = "", sender: str = LOOPED) -> str:
    """``ratios``: also save one query-compressed cache per question (the released 128x
    compressor; another ratio reuses its weights with more slots), with its timings.
    ``sender``: the reading model, Inkling 2 Mini (with ``inkling_state``) or any catalog
    model of the released translator."""
    import os

    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped, settings
    from speculative_encoding import encode as E
    from speculative_encoding import models as se_models
    from speculative_encoding import prompts as P
    from speculative_encoding.api import SpeculativeEncoder

    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")
    out = Path("/runs/swarm") / name
    out.mkdir(parents=True, exist_ok=True)
    docs = _documents([int(x) for x in lengths.split(",")], per_length, questions, seed)
    looped_sender = sender == LOOPED
    if looped_sender:
        state = torch.load(Path("/runs") / inkling_state, map_location="cpu")
        state = state.get("source", state)
    receivers = receivers.split(",")
    ratio_list = [float(r) for r in ratios.split(",") if r]
    report = {"name": name, "documents": {}, "receivers": {}, "ratios": ratio_list,
              "sender": sender, "gpu": torch.cuda.get_device_name(0)}
    compressor_paths = {}

    def translator_for(target):
        found = checkpoints.resolve("qwen3-14b", target, ratios=[128] if ratio_list else [])
        compressor_paths[target] = found.compressors.get(128.0)
        # The compressor reads the question through the receiver's own encoder input maps.
        sources = [target] if ratio_list else []
        if not looped_sender:
            sources = [sender] + [key for key in sources if key != sender]
        translator = checkpoints.load_checkpoint(found.checkpoint, sources=sources,
                                                 targets=[target])
        if looped_sender:
            checkpoints.add_source(translator, LOOPED, checkpoints.SourceGeometry(49, 2304))
            checkpoints.load_source_state(translator, LOOPED, state)
        return translator

    # -- sender side (GPU 0): Inkling reads each document once; the encoder memory is stored
    sender_device = torch.device("cuda:0")
    torch.cuda.set_device(sender_device)
    if looped_sender:
        source = looped.load_looped(INKLING_DIR, None, device=sender_device, name=LOOPED)
        tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    else:
        source, tokenizer = se_models.load_model(sender, device=sender_device)
    reader = SpeculativeEncoder(translator_for(receivers[0]), sender, receivers[0],
                                device=sender_device, level=0,
                                models={sender: (source, tokenizer)})
    reader.chunk = 8192
    memories = {}
    for doc_name, text, _ in docs:
        torch.cuda.synchronize(sender_device)
        began = time.perf_counter()
        memory = reader.encode_memory(text)
        torch.cuda.synchronize(sender_device)
        memories[doc_name] = memory
        report["documents"][doc_name] = {
            "source_tokens": int(memory.memory.shape[0]),
            "sender_read_and_encode_s": round(time.perf_counter() - began, 3)}
        print(json.dumps({doc_name: report["documents"][doc_name]}), flush=True)
    reader.release()
    del source, reader
    torch.cuda.empty_cache()

    # -- receiver side (GPU 1): per receiver, translate from memory into its cache (timed)
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    for target in receivers:
        translator = translator_for(target)
        enc = SpeculativeEncoder(translator, sender, target, device=device, level=0,
                                 load_source=False, models={sender: (None, tokenizer)},
                                 compressors={r: compressor_paths[target] for r in ratio_list})
        enc.chunk = 8192
        level = "0"
        for lv, compiled in LEVELS:
            try:
                E.set_executor(enc.translator, lv, compiled)
                enc.level = enc.direction.level = lv
                enc.encode(memory=memories["W-0"])
                level = f"{lv}{'+compile' if compiled else ''}"
                break
            except Exception:  # noqa: BLE001 - next level
                continue
        folder = out / target
        folder.mkdir(parents=True, exist_ok=True)
        timings = {}
        for doc_name, text, qa in docs:
            memory = memories[doc_name]
            asked = [enc.question(q, max_tokens=32, answer=a) for q, a in qa]
            sample = memory.sample(enc.target_tokenizer, enc.config, question=qa[0][0])
            for attempt in range(2):  # the first run of a shape includes compilation
                torch.cuda.synchronize(device)
                began = time.perf_counter()
                with torch.no_grad():
                    doc = P.document_tensors(sample, None, enc.reader, device)
                    states = E.decode_states(enc.direction, doc, enc.chunk, memory=memory.memory)
                    head, target_model = enc.translator.head(target), enc.target
                    cache = target_model.native_prefix(torch.tensor(sample.target.header_ids,
                                                                    device=device))
                    ids = torch.tensor(sample.target.doc_ids, device=device)
                    for first in range(0, states.shape[0], enc.write_chunk):
                        last = min(states.shape[0], first + enc.write_chunk)
                        with settings.autocast(device):
                            hidden = head(states[first:last])
                        cache, _ = target_model.write_prefix(
                            ids[first:last], hidden.to(target_model.dtype), cache,
                            doc.target_positions[first:last])
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - began
                del cache, states, doc
            timings[doc_name] = {"target_tokens": len(sample.target.doc_ids),
                                 "translate_s": round(seconds, 3)}
            encoded = enc.encode(memory=memory, questions=asked, ratios=ratio_list)
            encoded.save(folder, doc_name)  # the full cache and one compressed cache per question
            if ratio_list:
                per = {}
                for (_, ratio), item in encoded.compressed.items():
                    t = item.meta["timings"]
                    entry = per.setdefault(f"{ratio:g}", {"questions": 0, "slots": 0,
                                                          "select_s": 0.0, "compress_s": 0.0,
                                                          "write_s": 0.0})
                    entry["questions"] += 1
                    entry["slots"] += item.meta["slots"]
                    entry["select_s"] += t["snap_s"]
                    entry["compress_s"] += t["compress_s"]
                    entry["write_s"] += t["cartridge_write_s"]
                timings[doc_name]["compressed"] = {
                    r: {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}
                    for r, e in per.items()}
            print(json.dumps({target: {doc_name: timings[doc_name]}}), flush=True)
        report["receivers"][target] = {"level": level, "documents": timings}
        enc.release()
        del enc
        torch.cuda.empty_cache()
    runs.commit()
    text = json.dumps(report, indent=2)
    (out / "encode.json").write_text(text)
    runs.commit()
    return text


@app.function(image=vllm_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=3 * 60 * 60, memory=262144)
def serve_receiver(name: str, receiver: str, max_model_len: int = 40960) -> str:
    import os
    import subprocess

    folder = Path("/runs/swarm") / name / receiver
    out = folder / "serve.json"
    env = {**os.environ, "PYTHONPATH": "/repo"}
    subprocess.run(["/repo/.venv/bin/python", "/repo/scripts/swarm_serve.py", "--folder",
                    str(folder), "--out", str(out), "--max-model-len", str(max_model_len)],
                   env=env, check=True)
    hf_cache.commit()
    runs.commit()
    return out.read_text()


def summarize(encode: dict, served: dict) -> dict:
    """Per receiver and length, per **question handoff** (one agent taking over one document
    to answer one question):

    * text: vLLM time / questions;
    * translated: (translate time + vLLM time) / questions (the full cache serves every
      question of a document);
    * compressed: (translate time, shared by a document's questions, + per-question
      selection, compressor and slot write + vLLM time) / questions.

    ``kv_tokens_per_session``: prompt tokens a session holds in the KV cache;
    ``sessions_per_gpu``: the receiver's vLLM KV capacity / that. The sender's read is reported,
    not charged."""

    out = {}
    for receiver, serve in served.items():
        timings = encode["receivers"][receiver]["documents"]
        capacity = serve.get("kv_capacity_tokens")
        for group, g in serve["groups"].items():
            names = [n for n in timings if n.startswith(group + "-")]
            translate = sum(timings[n]["translate_s"] for n in names)
            sender = sum(encode["documents"][n]["sender_read_and_encode_s"] for n in names)
            q = g["questions"]
            row = {"doc_tokens": g["doc_tokens"], "documents": g["documents"], "questions": q,
                   "sender_read_s_per_doc_not_charged": round(sender / max(1, len(names)), 3)}
            for arm in g["arms"]:
                a = g["arms"][arm]
                seconds = a["seconds"]
                if arm == "translated":
                    seconds += translate
                elif arm.startswith("c"):
                    ratio = arm[1:]
                    extra = sum(sum(timings[n]["compressed"][ratio][k] for k in
                                    ("select_s", "compress_s", "write_s")) for n in names)
                    seconds += translate + extra
                per = seconds / max(1, a["questions"])
                row[arm] = {"gpu_s_per_question": round(per, 4), "correct": a["correct"],
                            "questions": a["questions"],
                            "kv_tokens_per_session": a["kv_tokens_per_session"],
                            "sessions_per_gpu": (int(capacity // a["kv_tokens_per_session"])
                                                 if capacity else None)}
            text = row.get("text", {}).get("gpu_s_per_question")
            for arm in g["arms"]:
                if text and arm != "text":
                    row[arm]["vs_text"] = round(row[arm]["gpu_s_per_question"] / text, 2)
            out.setdefault(receiver, {})[group] = row
    return out

@app.function(image=encode_image, volumes=VOLUMES, timeout=8 * 60 * 60, cpu=2, memory=8192)
def orchestrate(name: str, receivers: str = "ministral3-8b,qwen3-14b",
                lengths: str = "8192,16384,32768", per_length: int = 4, questions: int = 4,
                skip_encode: bool = False, ratios: str = "", sender: str = LOOPED,
                gpu: str = GPU) -> str:
    """The whole test server side: encode, then every receiver's serve in parallel, then the
    summary, all written to ``/runs/swarm/<name>/``."""

    folder = Path("/runs/swarm") / name
    if skip_encode:
        encode = json.loads((folder / "encode.json").read_text())
    else:
        encode = json.loads(encode_workload.with_options(gpu=f"{gpu}:2").remote(
            name, lengths, per_length, questions, receivers, ratios=ratios, sender=sender))
    names = receivers.split(",")
    served = {r: json.loads(t) for r, t in zip(names, serve_receiver.with_options(
        gpu=gpu).starmap([(name, r) for r in names]))}
    runs.reload()
    summary = summarize(encode, served)
    (folder / "serve.json").write_text(json.dumps(served, indent=2))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    runs.commit()
    return json.dumps(summary, indent=2)


@app.local_entrypoint()
def main(name: str = "swarm-1", receivers: str = "ministral3-8b,qwen3-14b",
         lengths: str = "8192,16384,32768", per_length: int = 4, questions: int = 4,
         skip_encode: bool = False):
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    if skip_encode:
        encode = None
    else:
        encode = json.loads(encode_workload.remote(name, lengths, per_length, questions,
                                                   receivers))
        (out / f"{name}-encode.json").write_text(json.dumps(encode, indent=2))
    names = receivers.split(",")
    served = {r: json.loads(t) for r, t in zip(names, serve_receiver.starmap(
        [(name, r) for r in names]))}
    (out / f"{name}-serve.json").write_text(json.dumps(served, indent=2))
    if encode is None:
        encode = json.loads((out / f"{name}-encode.json").read_text())
    summary = summarize(encode, served)
    (out / f"{name}-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def detached(name: str = "swarm-1", receivers: str = "ministral3-8b,qwen3-14b",
             skip_encode: bool = False, ratios: str = "", sender: str = LOOPED,
             gpu: str = GPU):
    """One remote call (``orchestrate``), so ``modal run --detach`` keeps the whole test alive if
    this client disconnects: ``modal run --detach scripts/swarm_loadtest.py::detached``."""

    print(orchestrate.remote(name, receivers, skip_encode=skip_encode, ratios=ratios,
                             sender=sender, gpu=gpu))


if __name__ == "__main__":
    import sys

    run_name = sys.argv[1] if len(sys.argv) > 1 else "swarm-1"
    extra = dict(arg.split("=", 1) for arg in sys.argv[2:])
    call = modal.Function.from_name("speculative-encoding-swarm", "orchestrate").spawn(
        run_name, **extra)
    print(f"spawned orchestrate({run_name!r}): {call.object_id}")
