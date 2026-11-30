"""Reproduce the paper's long-document speed claim ("4x faster than prefill at 32k, source memory
precomputed") on H100, and show it against both possible baselines.

    modal run --detach scripts/reproduce_speed.py::detached --name repro-h100

For each (source -> target) pair of the released translator and each length (WikiText of about
32k, 64k and 128k target tokens):

* **paper**: the translator decoder's time with the source's encoder memory precomputed
  (``decode_states``' ``decoder_s``: what the repo calls the paper's "encoder output cached"
  time), at the paper's fast-inference level;
* **end to end**: decoder + the target's output head + its cache writer (what a served
  handoff also pays before vLLM can use the cache);
* **HF prefill**: the target's own Hugging Face prefill of the same prompt ids;
* **vLLM prefill**: vLLM 0.24 prefilling the same prompt ids (one request, prefix caching off,
  one output token).

Every timing is the median of 3 runs after a warm-up run.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-reproduce")
HERE = Path(__file__).resolve().parent.parent
PAIRS = "qwen3-14b:ministral3-8b,qwen3-14b:ministral3-14b"
LENGTHS = "32768,65536,131072"

hf_image = (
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
)
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]

VLLM_SCRIPT = r'''
import json, statistics, sys, time
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from speculative_encoding.models import CATALOG, long_context_options
spec = json.load(open(sys.argv[1]))
target, prompts = spec["target"], spec["prompts"]
model = CATALOG[target]
longest = max(len(p["ids"]) for p in prompts) + 64
options = long_context_options(model.hf_id, model.revision, spec.get("options", {}), longest)
llm = LLM(model=model.hf_id, revision=model.revision, dtype="bfloat16", seed=0,
          max_model_len=longest, enable_prefix_caching=False, gpu_memory_utilization=0.85,
          generation_config="vllm", **options)
params = SamplingParams(temperature=0.0, max_tokens=1)
out = {}
for p in prompts:
    ids = p["ids"]
    times = []
    for attempt in range(4):
        started = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)
        times.append(time.perf_counter() - started)
    out[p["name"]] = {"tokens": len(ids), "vllm_prefill_s": round(statistics.median(times[1:]), 4),
                      "runs": [round(t, 4) for t in times]}
    print(json.dumps({p["name"]: out[p["name"]]}), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=2)
'''


def _median(run, repeats=3):
    import torch

    run()  # warm-up: compilation, allocator
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return round(statistics.median(times), 4)


@app.function(image=hf_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS,
              timeout=4 * 60 * 60, memory=262144)
def hf_timings(name: str, pairs: str = PAIRS, lengths: str = LENGTHS, gpu: str = "H100") -> str:
    import gc

    import torch
    from datasets import load_dataset

    from speculative_encoding import checkpoints, settings
    from speculative_encoding import encode as E
    from speculative_encoding import prompts as P
    from speculative_encoding.api import SpeculativeEncoder

    out = Path("/runs/repro") / name
    out.mkdir(parents=True, exist_ok=True)
    filler = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                  split="train[:20%]")["text"])
    report = {"gpu": torch.cuda.get_device_name(0), "pairs": {}}
    for pair in pairs.split(","):
        source, target = pair.split(":")
        found = checkpoints.resolve(source, target)
        enc = SpeculativeEncoder.from_pretrained(found.checkpoint, source, target, device="cuda")
        hf_cache.commit()
        enc.chunk = 32768
        rows, prompts = {}, []
        for tokens in map(int, lengths.split(",")):
            text = filler[:tokens * 4]
            memory = enc.encode_memory(text)  # the source's read and encoder: precomputed
            sample = memory.sample(enc.target_tokenizer, enc.config)
            ids = sample.target.header_ids + sample.target.doc_ids
            device = enc.device
            doc = P.document_tensors(sample, None, enc.reader, device)
            timings = {}

            def decoder_only():
                timings.clear()
                return E.decode_states(enc.direction, doc, enc.chunk, timings=timings,
                                       memory=memory.memory)

            decoder_only()
            decoder_runs = []
            for _ in range(3):
                decoder_only()
                decoder_runs.append(timings["decoder_s"])
            states = decoder_only()
            head, model = enc.translator.head(target), enc.target
            doc_ids = torch.tensor(sample.target.doc_ids, device=device)

            def end_to_end():
                s = E.decode_states(enc.direction, doc, enc.chunk, memory=memory.memory)
                cache = model.native_prefix(torch.tensor(sample.target.header_ids, device=device))
                with torch.no_grad():
                    for first in range(0, s.shape[0], enc.write_chunk):
                        last = min(s.shape[0], first + enc.write_chunk)
                        with settings.autocast(device):
                            hidden = head(s[first:last])
                        cache, _ = model.write_prefix(doc_ids[first:last],
                                                      hidden.to(model.dtype), cache,
                                                      doc.target_positions[first:last])
                return cache

            ids_tensor = torch.tensor(ids, device=device)
            entry = {"target_tokens": len(ids),
                     "paper_decoder_s": round(statistics.median(decoder_runs), 4),
                     "end_to_end_s": _median(end_to_end),
                     "hf_prefill_s": _median(lambda: model.native_prefix(ids_tensor))}
            key = f"{source}->{target}@{tokens}"
            rows[key] = entry
            prompts.append({"name": key, "ids": ids})
            print(json.dumps({key: entry}), flush=True)
            del states, memory, doc
            gc.collect()
            torch.cuda.empty_cache()
        report["pairs"][pair] = rows
        # The target's vLLM options as the repo serves it (text-only, Ministral's untied
        # embeddings and tokenizer mode): ``SpeculativeEncoder.engine["options"]``.
        (out / f"prompts-{target}.json").write_text(json.dumps(
            {"target": target, "prompts": prompts, "options": enc.engine["options"]}))
        enc.release()
        del enc
        gc.collect()
        torch.cuda.empty_cache()
    (out / "hf.json").write_text(json.dumps(report, indent=2))
    runs.commit()
    return json.dumps(report)


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, secrets=SECRETS,
              timeout=2 * 60 * 60, memory=131072)
def vllm_timings(name: str, target: str) -> str:
    import os
    import subprocess

    folder = Path("/runs/repro") / name
    script = Path("/tmp/vllm_prefill.py")
    script.write_text(VLLM_SCRIPT)
    out = folder / f"vllm-{target}.json"
    subprocess.run(["/repo/.venv/bin/python", str(script), str(folder / f"prompts-{target}.json"),
                    str(out)], env={**os.environ, "PYTHONPATH": "/repo"}, check=True)
    hf_cache.commit()
    runs.commit()
    return out.read_text()


@app.function(image=hf_image, volumes=VOLUMES, timeout=6 * 60 * 60, cpu=2, memory=8192)
def orchestrate(name: str, pairs: str = PAIRS, lengths: str = LENGTHS, gpu: str = "H100") -> str:
    hf = json.loads(hf_timings.with_options(gpu=gpu).remote(name, pairs, lengths))
    targets = sorted({pair.split(":")[1] for pair in pairs.split(",")})
    vllm = {}
    for target, text in zip(targets, vllm_timings.with_options(gpu=gpu).starmap(
            [(name, t) for t in targets])):
        vllm.update(json.loads(text))
    summary = {"gpu": hf["gpu"], "rows": {}}
    for pair, rows in hf["pairs"].items():
        for key, entry in rows.items():
            v = vllm.get(key, {}).get("vllm_prefill_s")
            summary["rows"][key] = {
                **entry, "vllm_prefill_s": v,
                "speedup_paper_vs_hf": round(entry["hf_prefill_s"] / entry["paper_decoder_s"], 2),
                "speedup_paper_vs_vllm": round(v / entry["paper_decoder_s"], 2) if v else None,
                "speedup_end_to_end_vs_hf": round(entry["hf_prefill_s"] / entry["end_to_end_s"], 2),
                "speedup_end_to_end_vs_vllm": round(v / entry["end_to_end_s"], 2) if v else None}
    runs.reload()
    (Path("/runs/repro") / name / "summary.json").write_text(json.dumps(summary, indent=2))
    runs.commit()
    return json.dumps(summary, indent=2)


@app.local_entrypoint()
def detached(name: str = "repro-h100", pairs: str = PAIRS, lengths: str = LENGTHS,
             gpu: str = "H100"):
    """One remote call, so ``modal run --detach`` survives a dropped client."""

    print(orchestrate.remote(name, pairs, lengths, gpu))
