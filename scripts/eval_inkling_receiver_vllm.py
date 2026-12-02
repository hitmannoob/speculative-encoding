"""Single-GPU paired receiver evaluation: arbitrary senders -> vLLM Inkling 2 Mini.

Uses the exact same 245-question ``RECEIVER_SUITE`` (HotpotQA, SQuAD, BoolQ, RACE, QuALITY,
long16k; ``seed=2026``), strict graders, and McNemar paired statistics as
``scripts/eval_inkling.py::receiver_suite``, but runs on ONE RTX PRO 6000 Blackwell GPU at a time
in two sequential phases:

1. ``extract_sender_states`` (``transformers==5.24.1`` image, 1 GPU):
   Loads each sender one at a time, runs ``sender`` + frozen translator + ``recv-s2`` Inkling
   decoder, and writes compact ``[doc_tokens, 8, 768]`` bf16 states to the runs volume.
2. ``eval_vllm_inkling`` (``vllm/vllm-openai:inkling-2-mini`` image, 1 GPU):
   Loads vLLM Inkling 2 Mini (``enable_prefix_caching=True``) + Inkling's ``UnifiedHead`` and
   injects each sender's states in-place via ``VLLMLoopedCacheWriter`` (48 paged KV caches +
   48 ``INKLING_SCONV_SWA`` short-conv caches), answering both native and translated arms on the
   exact same vLLM engine.

Usage:
    modal run --detach scripts/eval_inkling_receiver_vllm.py::detached \
        --senders llama31-8b,gemma3-12b,gemma4-12b --tag remaining3
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-inkling-receiver-vllm")

GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
HERE = Path(__file__).resolve().parent.parent

hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "datasets",
                    "einops", "fla-core==0.6.0", "flash-linear-attention==0.6.0")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "PYTHONPATH": "/repo"})
    .add_local_dir(HERE / "speculative_encoding", "/repo/speculative_encoding")
    .add_local_file(HERE / "scripts" / "eval_inkling.py", "/repo/scripts/eval_inkling.py")
)

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini", add_python="3.12")
    .entrypoint([])
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
          "PYTHONPATH": "/repo"})
    .add_local_dir(HERE / "speculative_encoding", "/repo/speculative_encoding")
)

weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _doc_key(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


@app.function(
    image=hf_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
    timeout=3 * 60 * 60, memory=196608,
)
def extract_sender_states(
    run: str = "recv-s2",
    state_file: str = "latest.pt",
    senders: str = "llama31-8b,gemma3-12b,gemma4-12b",
    tag: str = "remaining3",
    seed: int = 2026,
    counts: dict | None = None,
) -> dict:
    """Phase 1: extract Inkling decoder states ``[doc_tokens, 8, 768]`` for every sender."""

    import gc
    import glob
    import sys
    from types import SimpleNamespace

    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    sys.path.insert(0, "/repo/scripts")
    import eval_inkling as EI

    from speculative_encoding import checkpoints, encode as E, looped, models as se_models, prompts as P
    from speculative_encoding.translator import fast_inference
    from speculative_encoding.translator.model import TargetGeometry

    os.environ.setdefault("UT_BF16_CACHE_TOLERANCE", "6e-2")
    started = time.perf_counter()
    sender_list = [s.strip() for s in senders.split(",") if s.strip()]
    work_dir = Path(f"/runs/{run}/vllm-eval-{tag}")
    states_root = work_dir / "states"
    states_root.mkdir(parents=True, exist_ok=True)

    rows = EI._suite_rows(counts or EI.RECEIVER_SUITE, seed)
    inkling_tok = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))

    # Load Inkling's normed input embedding weights ONLY (strictly .embed.weight, NOT unembed.weight)
    embed_w = embed_norm_w = None
    embed_key = norm_key = None
    for sf in sorted(glob.glob(f"{INKLING_DIR}/*.safetensors")):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".embed.weight") or k.endswith(".embed_tokens.weight"):
                    embed_w, embed_key = f.get_tensor(k), k
                elif k.endswith(".embed_norm.weight"):
                    embed_norm_w, norm_key = f.get_tensor(k), k
    assert embed_w is not None and embed_norm_w is not None, (embed_key, norm_key)
    print(f"Loaded Inkling embed weights: {embed_key} {tuple(embed_w.shape)}, "
          f"{norm_key} {tuple(embed_norm_w.shape)}", flush=True)
    embed_w = embed_w.to("cuda", torch.bfloat16)
    embed_norm_w = embed_norm_w.to("cuda", torch.bfloat16)

    def inkling_embed(ids: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.embedding(ids.to("cuda"), embed_w)
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * embed_norm_w

    reader = SimpleNamespace(embed=inkling_embed, dtype=torch.bfloat16, device=torch.device("cuda"))

    # Load translator with all requested senders + recv-s2 Inkling target decoder/head
    folder = checkpoints.resolve("qwen3-14b", "ministral3-8b").checkpoint
    translator = checkpoints.load_checkpoint(folder, sources=sender_list, targets=[])
    checkpoints.add_target(translator, LOOPED, TargetGeometry(96, 2304), state_init="random")
    saved = torch.load(Path("/runs") / run / state_file, map_location="cpu")
    checkpoints.load_target_state(translator, LOOPED, saved.get("target", saved))
    translator = translator.to("cuda").eval().requires_grad_(False)
    level = 0
    try:
        fast_inference.install(6)
        level = 6
    except Exception:
        fast_inference.install(0)
    print(f"Loaded translator (level={level}) for senders={sender_list}", flush=True)

    cfg = {**P.SERVING_CONFIG, "name": P.SERVING_ARM, "max_doc_tokens": 10 ** 7}

    # Pre-render Inkling side once per row and group unique docs
    doc_entries: dict[str, dict] = {}
    doc_order: list[str] = []
    for row in rows:
        dk = _doc_key(row["document"])
        chat = P.chat_row(row["task"], row["id"], row["document"], question=row["question"])
        rendered = P.render(inkling_tok, chat, document=chat["document"], target_text=None)
        max_tokens = {"short": 32, "yesno": 8, "choice": 8}[row["grade"]]
        q_meta = {
            "task": row["task"],
            "id": row["id"],
            "grade": row["grade"],
            "gold": row["gold"],
            "golds": row.get("golds"),
            "letters": row.get("letters"),
            "max_tokens": max_tokens,
            "after_ids": list(rendered.after_ids),
        }
        if dk not in doc_entries:
            doc_entries[dk] = {
                "doc_key": dk,
                "task": row["task"],
                "document": chat["document"],
                "header_ids": list(rendered.header_ids),
                "doc_ids": list(rendered.doc_ids),
                "questions": [],
            }
            doc_order.append(dk)
        doc_entries[dk]["questions"].append(q_meta)

    print(f"Suite has {len(rows)} questions across {len(doc_order)} unique documents", flush=True)

    sender_stats = {}
    for sender_key in sender_list:
        t_s = time.perf_counter()
        out_dir = states_root / sender_key
        out_dir.mkdir(parents=True, exist_ok=True)
        sender, sender_tok = se_models.load_model(sender_key, device="cuda")
        hf_cache.commit()
        direction = E.Direction(translator, sender_key, LOOPED, level, False, 0)
        done_count = skipped_count = 0

        for idx, dk in enumerate(doc_order):
            entry = doc_entries[dk]
            out_file = out_dir / f"{dk}.pt"
            if out_file.exists():
                done_count += 1
                continue
            try:
                chat = P.chat_row(entry["task"], dk, entry["document"], question=".")
                sample = P.make_sample(chat, sender_tok, inkling_tok, kind="task", config=cfg)
                with torch.no_grad():
                    host = se_models.source_rows_host(
                        sender, sample.source.header_ids, sample.source.doc_ids, "cuda")
                    doc_tensors = P.document_tensors(sample, host, reader, torch.device("cuda"))
                    states = E.decode_states(direction, doc_tensors, 8192).to(torch.bfloat16).cpu()
                torch.save(states, out_file)
                del states, doc_tensors, host
                done_count += 1
            except torch.OutOfMemoryError as err:
                print(f"  [OOM] {sender_key} {dk} ({len(entry['doc_ids'])} tok): {str(err)[:120]}",
                      flush=True)
                skipped_count += 1
                torch.cuda.empty_cache()
            if (idx + 1) % 50 == 0 or (idx + 1) == len(doc_order):
                print(f"  [{sender_key}] {idx + 1}/{len(doc_order)} docs "
                      f"(ok={done_count}, oom={skipped_count}, {time.perf_counter()-t_s:.1f}s)",
                      flush=True)
                runs.commit()

        sender_stats[sender_key] = {
            "docs_ok": done_count, "docs_oom": skipped_count,
            "seconds": round(time.perf_counter() - t_s, 1),
        }
        del sender
        gc.collect()
        torch.cuda.empty_cache()

    manifest = {
        "run": run,
        "state_file": state_file,
        "step": saved.get("step"),
        "seed": seed,
        "senders": sender_list,
        "sender_stats": sender_stats,
        "documents": [
            {k: v for k, v in doc_entries[dk].items() if k != "document"}
            for dk in doc_order
        ],
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest))
    runs.commit()
    hf_cache.commit()
    return {
        "work_dir": str(work_dir),
        "num_questions": len(rows),
        "num_unique_docs": len(doc_order),
        "sender_stats": sender_stats,
        "seconds": round(time.perf_counter() - started, 1),
    }


PHASE2_VLLM_SCRIPT = r'''
import json, math, re, shutil, time, torch
from pathlib import Path
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from speculative_encoding import checkpoints, prompts as P
from speculative_encoding.serving.vllm_looped_target import VLLMLoopedCacheWriter

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--work-dir", required=True)
ap.add_argument("--state-path", required=True)
ap.add_argument("--out-json", required=True)
ap.add_argument("--keep-states", action="store_true")
args = ap.parse_args()

INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
work_dir = Path(args.work_dir)
manifest = json.loads((work_dir / "manifest.json").read_text())
states_root = work_dir / "states"
senders = manifest["senders"]

def grade(row, text):
    reply = text.strip()
    if row["grade"] == "short":
        golds = row.get("golds") or [row["gold"]]
        em = max(float(P.normalize_text(reply) == P.normalize_text(g)) for g in golds)
        f1 = max(P.token_f1(reply, g) for g in golds)
        return {"correct": bool(em or f1 >= 0.5), "em": em, "f1": round(f1, 4)}
    if row["grade"] == "yesno":
        words = P.normalize_text(reply).split()
        return {"correct": bool(words) and words[0] == row["gold"]}
    match = re.search(rf"\b([{row['letters']}])\b", reply.replace("*", ""))
    return {"correct": bool(match) and match.group(1) == row["gold"],
            "parsed": match.group(1) if match else None}

def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def summarize(results):
    tasks = {}
    for result in results:
        if result.get("skipped"):
            tasks.setdefault(result["task"], {"skipped": 0})["skipped"] = (
                tasks.get(result["task"], {}).get("skipped", 0) + 1)
            continue
        t = tasks.setdefault(result["task"], {"skipped": 0, "fallback_short": 0})
        for key in ("n", "translated", "native", "both", "only_native", "only_translated"):
            t.setdefault(key, 0)
        tr, na = result["translated"]["correct"], result["native"]["correct"]
        t["n"] += 1
        t["fallback_short"] += int(bool(result.get("fallback_short")))
        t["translated"] += tr
        t["native"] += na
        t["both"] += tr and na
        t["only_native"] += na and not tr
        t["only_translated"] += tr and not na
        if "f1" in result["translated"]:
            t["translated_f1"] = t.get("translated_f1", 0.0) + result["translated"]["f1"]
            t["native_f1"] = t.get("native_f1", 0.0) + result["native"]["f1"]
    pooled = {"n": 0, "translated": 0, "native": 0, "only_native": 0, "only_translated": 0,
              "fallback_short": 0}
    for t in tasks.values():
        if not t.get("n"):
            continue
        for arm in ("translated_f1", "native_f1"):
            if arm in t:
                t[arm] = round(t[arm] / t["n"], 4)
        t["translated_acc"] = round(t["translated"] / t["n"], 4)
        t["native_acc"] = round(t["native"] / t["n"], 4)
        t["retention"] = round(t["translated"] / max(1, t["native"]), 4)
        t["mcnemar_p"] = round(mcnemar(t["only_native"], t["only_translated"]), 4)
        for k in pooled:
            pooled[k] += t.get(k, 0)
    pooled["translated_acc"] = round(pooled["translated"] / max(1, pooled["n"]), 4)
    pooled["native_acc"] = round(pooled["native"] / max(1, pooled["n"]), 4)
    pooled["retention"] = round(pooled["translated"] / max(1, pooled["native"]), 4)
    pooled["mcnemar_p"] = round(mcnemar(pooled["only_native"], pooled["only_translated"]), 4)
    return {"pooled": pooled, "tasks": tasks}

t0 = time.perf_counter()
llm = LLM(
    model=INKLING_DIR,
    max_model_len=40960,
    gpu_memory_utilization=0.70,
    language_model_only=True,
    enable_prefix_caching=True,
    enforce_eager=True,
    seed=0,
)
load_s = round(time.perf_counter() - t0, 2)
writer = VLLMLoopedCacheWriter(llm, min_tail=4)

# Load ONLY Inkling's trained UnifiedHead (~687 MB)
found = checkpoints.resolve("qwen3-14b", "ministral3-8b")
translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[])
checkpoints.add_target(translator, LOOPED, writer.target_geometry(), state_init="random")
saved = torch.load(args.state_path, map_location="cpu")
checkpoints.load_target_state(translator, LOOPED, saved.get("target", saved))
head = translator.head(LOOPED).to("cuda").eval().requires_grad_(False)
del translator
torch.cuda.empty_cache()

print(f"Loaded vLLM Inkling + head in {load_s}s, peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
      flush=True)

# Warmup
llm.generate([TokensPrompt(prompt_token_ids=[1, 2] + [100] * 128, cache_salt="warmup")],
             SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)

by_sender = {s: [] for s in senders}
docs = manifest["documents"]
t_eval = time.perf_counter()

for idx, doc in enumerate(docs):
    dk = doc["doc_key"]
    hdr = doc["header_ids"]
    doc_ids = doc["doc_ids"]
    qs = doc["questions"]
    hdr_streams = writer.header_streams(hdr)

    # 1. Native Inkling answers (computed once per doc, shared across all senders)
    native_by_q = {}
    for q in qs:
        prompt_ids = hdr + doc_ids + q["after_ids"]
        sp = SamplingParams(temperature=0.0, max_tokens=int(q["max_tokens"]))
        text = llm.generate(
            [TokensPrompt(prompt_token_ids=prompt_ids, cache_salt=f"nat-{dk}")],
            sp, use_tqdm=False,
        )[0].outputs[0].text
        native_by_q[q["id"]] = {"reply": text.strip()[:200], **grade(q, text)}

    # 2. Each sender's translated states injected into vLLM Inkling
    for sender_key in senders:
        st_path = states_root / sender_key / f"{dk}.pt"
        if not st_path.exists():
            for q in qs:
                by_sender[sender_key].append({
                    "sender": sender_key, "task": q["task"], "id": q["id"],
                    "gold": q["gold"], "skipped": "missing_states",
                })
            continue
        states = torch.load(st_path, map_location="cpu")
        salt = f"tr-{sender_key}-{dk}"
        inj = writer.inject_prefix(hdr, doc_ids, cache_salt=salt, states=states,
                                   head=head, header_streams=hdr_streams)
        del states
        for q in qs:
            prompt_ids = hdr + doc_ids + q["after_ids"]
            sp = SamplingParams(temperature=0.0, max_tokens=int(q["max_tokens"]))
            text = llm.generate(
                [TokensPrompt(prompt_token_ids=prompt_ids, cache_salt=salt)],
                sp, use_tqdm=False,
            )[0].outputs[0].text
            by_sender[sender_key].append({
                "sender": sender_key, "task": q["task"], "id": q["id"], "gold": q["gold"],
                "doc_tokens": len(doc_ids), "write_total": inj["write_total"],
                "tail": inj["tail_tokens"], "fallback_short": inj["write_total"] == 0,
                "translated": {"reply": text.strip()[:200], **grade(q, text)},
                "native": native_by_q[q["id"]],
            })

    if (idx + 1) % 40 == 0 or (idx + 1) == len(docs):
        print(f"  [vllm eval] {idx + 1}/{len(docs)} docs ({time.perf_counter()-t_eval:.1f}s)",
              flush=True)

# Summarize (both overall and strictly write_total > 0)
summary_all = {s: summarize(by_sender[s]) for s in senders}
summary_injected_only = {
    s: summarize([r for r in by_sender[s] if not r.get("fallback_short")])
    for s in senders
}

report = {
    "job": "receiver_suite_vllm",
    "gpu": torch.cuda.get_device_name(0),
    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    "run": manifest["run"],
    "state_file": manifest["state_file"],
    "step": manifest["step"],
    "seed": manifest["seed"],
    "load_seconds": load_s,
    "eval_seconds": round(time.perf_counter() - t_eval, 1),
    "senders": summary_all,
    "senders_injected_only": summary_injected_only,
}
Path(args.out_json).write_text(json.dumps(report, indent=2))
with open(Path(args.out_json).with_suffix(".jsonl"), "w") as handle:
    for s in senders:
        for rec in by_sender[s]:
            handle.write(json.dumps(rec) + "\n")

if not args.keep_states and states_root.exists():
    shutil.rmtree(states_root, ignore_errors=True)

print("\n=== RECEIVER SUITE (vLLM Inkling) SUMMARY ===", flush=True)
print(json.dumps(report, indent=2), flush=True)
'''


@app.function(
    image=vllm_image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS,
    timeout=2 * 60 * 60, memory=131072,
)
def eval_vllm_inkling(
    run: str = "recv-s2",
    state_file: str = "latest.pt",
    tag: str = "remaining3",
    keep_states: bool = False,
) -> str:
    """Phase 2: evaluate all extracted senders inside vLLM Inkling 2 Mini."""

    runs.reload()
    work_dir = Path(f"/runs/{run}/vllm-eval-{tag}")
    out_json = Path(f"/runs/{run}/receiver-suite-vllm-{tag}.json")
    script = Path("/tmp/eval_vllm_inkling_receiver.py")
    script.write_text(PHASE2_VLLM_SCRIPT)
    cmd = [
        "/usr/bin/python3", str(script),
        "--work-dir", str(work_dir),
        "--state-path", str(Path("/runs") / run / state_file),
        "--out-json", str(out_json),
    ]
    if keep_states:
        cmd.append("--keep-states")
    proc = subprocess.run(cmd, env=os.environ, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_vllm_inkling failed with rc={proc.returncode}")
    runs.commit()
    hf_cache.commit()
    return out_json.read_text()


@app.function(image=hf_image, volumes=VOLUMES, timeout=5 * 60 * 60, cpu=2, memory=8192)
def orchestrate(
    run: str = "recv-s2",
    state_file: str = "latest.pt",
    senders: str = "llama31-8b,gemma3-12b,gemma4-12b",
    tag: str = "remaining3",
    seed: int = 2026,
    skip_extract: bool = False,
) -> str:
    if not skip_extract:
        extract_sender_states.remote(run, state_file, senders, tag, seed)
    return eval_vllm_inkling.remote(run, state_file, tag)


@app.local_entrypoint()
def detached(
    run: str = "recv-s2",
    state_file: str = "latest.pt",
    senders: str = "llama31-8b,gemma3-12b,gemma4-12b",
    tag: str = "remaining3",
    seed: int = 2026,
    skip_extract: bool = False,
):
    text = orchestrate.remote(run, state_file, senders, tag, seed, skip_extract)
    out = HERE / "runs" / f"receiver-suite-vllm-{run}-{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n")
    print(text)
