"""Swarm load test, translation inside vLLM: Inkling 2 Mini reads each document once; each receiver
agent is a vLLM engine whose ``CrossModelKVConnector`` translates Inkling's stored encoder memory
on the same GPU, on a background thread, and copies the cache GPU to GPU into vLLM's paged
blocks. No host copy, no second process: the comparison with the text arm is one GPU against one
GPU, same requests, same batching.

    modal run --detach scripts/swarm_xmodel.py::detached --name xmodel-1

1. ``encode_memories`` (1 GPU, HF + transformers 5.24 for Inkling): the documents of
   ``swarm_loadtest.py`` (same builder and seed, so the same documents and questions), Inkling's
   read and the translator's encoder, saved as ``EncodedMemory`` files. The sender's read is not
   charged to either arm (it reads the context either way).
2. ``serve_receiver`` (1 GPU each, the repo's vLLM 0.24 env): ``swarm_xmodel_serve.py`` serves both
   arms with one engine (separate cache salts) and times them.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-xmodel")
GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
HERE = Path(__file__).resolve().parent.parent
SHORT = " Answer with just the answer, in a few words, with no explanation."

encode_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "datasets")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE / "speculative_encoding", "/root/speculative_encoding")
)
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
        "cd /repo && uv run python -m speculative_encoding.serving.transformers_compat --install")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "scripts" / "swarm_xmodel_serve.py", "/repo/scripts/swarm_xmodel_serve.py")
)
inkling_vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini", add_python="3.12")
    .entrypoint([])
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
          "PYTHONPATH": "/repo"})
    .add_local_dir(HERE / "speculative_encoding", "/repo/speculative_encoding")
    .add_local_file(HERE / "scripts" / "swarm_xmodel_encode_vllm.py",
                    "/repo/scripts/swarm_xmodel_encode_vllm.py")
)
weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _documents(lengths, per_length, questions, seed):
    """The same builder as ``swarm_loadtest._documents`` (same seed: same documents)."""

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


@app.function(image=encode_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=3 * 60 * 60, memory=262144)
def encode_memories(name: str, lengths: str = "8192,16384,32768", per_length: int = 4,
                    questions: int = 4, receiver: str = "ministral3-8b", seed: int = 7,
                    inkling_state: str = "ink-s2/state-step1500.pt") -> str:
    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped
    from speculative_encoding.api import SpeculativeEncoder

    out = Path("/runs/xmodel") / name
    out.mkdir(parents=True, exist_ok=True)
    docs = _documents([int(x) for x in lengths.split(",")], per_length, questions, seed)
    state = torch.load(Path("/runs") / inkling_state, map_location="cpu")
    state = state.get("source", state)
    found = checkpoints.resolve("qwen3-14b", receiver)
    translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[receiver])
    checkpoints.add_source(translator, LOOPED, checkpoints.SourceGeometry(49, 2304))
    checkpoints.load_source_state(translator, LOOPED, state)
    source = looped.load_looped(INKLING_DIR, None, device="cuda", name=LOOPED)
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    reader = SpeculativeEncoder(translator, LOOPED, receiver, device="cuda", level=0,
                                models={LOOPED: (source, tokenizer)})
    reader.chunk = 8192
    report = {"documents": {}}
    for doc_name, text, qa in docs:
        torch.cuda.synchronize()
        began = time.perf_counter()
        memory = reader.encode_memory(text)
        torch.cuda.synchronize()
        memory.save(out / f"mem-{doc_name}.safetensors", dtype=torch.bfloat16)
        report["documents"][doc_name] = {
            "source_tokens": int(memory.memory.shape[0]), "questions": qa,
            "sender_read_and_encode_s": round(time.perf_counter() - began, 3)}
        print(json.dumps({doc_name: report["documents"][doc_name]["source_tokens"]}), flush=True)
    report["inkling_state"] = inkling_state
    (out / "docs.json").write_text(json.dumps(report, indent=2))
    runs.commit()
    hf_cache.commit()
    return json.dumps({k: {x: v[x] for x in ("source_tokens", "sender_read_and_encode_s")}
                       for k, v in report["documents"].items()})


@app.function(image=inkling_vllm_image, gpu="RTX-PRO-6000", volumes=VOLUMES, secrets=SECRETS,
              timeout=60 * 60, memory=131072)
def encode_memories_vllm(name: str, receiver: str = "qwen3-14b",
                         inkling_state: str = "ink-s2-long/source-inkling2-mini-step250.pt") -> str:
    """Encode ``raw_docs.json`` with Inkling 2 Mini running inside vLLM (Blackwell only)."""

    import os
    import subprocess

    runs.reload()
    folder = Path("/runs/xmodel") / name
    subprocess.run(
        ["/usr/bin/python3", "/repo/scripts/swarm_xmodel_encode_vllm.py",
         "--folder", str(folder),
         "--inkling-state", inkling_state,
         "--receiver", receiver],
        env=os.environ, check=True,
    )
    runs.commit()
    hf_cache.commit()
    report = json.loads((folder / "docs.json").read_text())
    return json.dumps({
        k: {x: v[x] for x in ("source_tokens", "sender_read_s", "encoder_s",
                              "sender_read_and_encode_s") if x in v}
        for k, v in report["documents"].items()
    })


@app.function(image=vllm_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
              timeout=3 * 60 * 60, memory=262144)
def serve_receiver(name: str, receiver: str, engine_from: str = "swarm/swarm-1",
                   out_tag: str = "") -> str:
    import os
    import subprocess

    runs.reload()
    folder = Path("/runs/xmodel") / name
    suffix = f"-{out_tag}" if out_tag else ""
    out = folder / f"serve-{receiver}{suffix}.json"
    subprocess.run(["/repo/.venv/bin/python", "/repo/scripts/swarm_xmodel_serve.py",
                    "--folder", str(folder), "--receiver", receiver,
                    "--engine", str(Path("/runs") / engine_from / receiver / "engine.json"),
                    "--out", str(out)],
                   env={**os.environ, "PYTHONPATH": "/repo"}, check=True)
    hf_cache.commit()
    runs.commit()
    return out.read_text()


@app.function(image=encode_image, volumes=VOLUMES, timeout=8 * 60 * 60, cpu=2, memory=8192)
def orchestrate(name: str, receivers: str = "ministral3-8b,qwen3-14b", gpu: str = GPU,
                skip_encode: bool = False, out_tag: str = "",
                inkling_state: str = "ink-s2-long/source-inkling2-mini-step250.pt",
                sender_backend: str = "vllm", sender_gpu: str = "RTX-PRO-6000") -> str:
    if not skip_encode:
        if sender_backend == "vllm":
            folder = Path("/runs/xmodel") / name
            folder.mkdir(parents=True, exist_ok=True)
            docs = _documents([8192, 16384, 32768], 4, 4, 7)
            (folder / "raw_docs.json").write_text(json.dumps(docs))
            runs.commit()
            encode_memories_vllm.with_options(gpu=sender_gpu).remote(
                name, receiver=receivers.split(",")[0], inkling_state=inkling_state)
        else:
            encode_memories.with_options(gpu=sender_gpu).remote(
                name, receiver=receivers.split(",")[0], inkling_state=inkling_state)
    names = receivers.split(",")
    served = {r: json.loads(t) for r, t in zip(names, serve_receiver.with_options(
        gpu=gpu).starmap([(name, r, "swarm/swarm-1", out_tag) for r in names]))}
    runs.reload()
    docs_report = json.loads((Path("/runs/xmodel") / name / "docs.json").read_text())
    summary = {"sender": {
        "backend": docs_report.get("sender_backend", "hf"),
        "gpu": docs_report.get("gpu"),
        "inkling_state": docs_report.get("inkling_state"),
        "peak_gb": docs_report.get("peak_gb"),
        "docs": {k: {x: v[x] for x in ("source_tokens", "sender_read_s", "encoder_s",
                                       "sender_read_and_encode_s") if x in v}
                 for k, v in docs_report.get("documents", {}).items()},
    }}
    for receiver, report in served.items():
        for group, g in report["groups"].items():
            q = g["questions"]
            summary.setdefault(receiver, {})[group] = {
                "gpu": report.get("gpu"),
                "writer": report.get("writer"),
                "doc_tokens": g["doc_tokens"], "questions": q,
                "text_seconds": g["text_seconds"],
                "xmodel_seconds": g["xmodel_seconds"],
                "sample_seconds_inside": g.get("sample_seconds_inside"),
                "decoder_seconds_inside": g.get("decoder_seconds_inside"),
                "writer_seconds_inside": g.get("writer_seconds_inside"),
                "text_gpu_s_per_question": round(g["text_seconds"] / q, 4),
                "xmodel_gpu_s_per_question": round(g["xmodel_seconds"] / q, 4),
                "xmodel_vs_text": round(g["xmodel_seconds"] / g["text_seconds"], 2),
                "peak_gb": g.get("peak_gb"),
                "text_correct": g["text_correct"], "xmodel_correct": g["xmodel_correct"],
                "translated_in_vllm": g.get("translated", 0)}
    suffix = f"-{out_tag}" if out_tag else ""
    (Path("/runs/xmodel") / name / f"summary{suffix}.json").write_text(
        json.dumps(summary, indent=2))
    runs.commit()
    return json.dumps(summary, indent=2)


@app.local_entrypoint()
def detached(name: str = "xmodel-1", receivers: str = "ministral3-8b,qwen3-14b",
             gpu: str = GPU, skip_encode: bool = False, out_tag: str = "",
             inkling_state: str = "ink-s2-long/source-inkling2-mini-step250.pt",
             sender_backend: str = "vllm", sender_gpu: str = "RTX-PRO-6000"):
    """One remote call, so ``modal run --detach`` survives a dropped client."""

    print(orchestrate.remote(name, receivers, gpu, skip_encode, out_tag, inkling_state,
                             sender_backend, sender_gpu))
