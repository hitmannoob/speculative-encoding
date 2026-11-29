"""Modal jobs for adding Inkling 2 Mini as a translator source, on one RTX PRO 6000 (96 GB).

    modal run scripts/modal_inkling.py::run_env_check      # step 1: a released pair on this stack
    modal run scripts/modal_inkling.py::run_inkling_smoke  # step 3: Inkling -> Ministral 3 8B, untrained

Each job returns a JSON report; the local entrypoints print it and write it to ``runs/``.

Weights: Inkling 2 Mini comes from the ``inkling-2-mini-weights`` volume (the pinned catalog
revision, verified file for file); the receivers and the released translator come from
Hugging Face into the ``speculative-encoding-hf-cache`` volume. Only ungated receivers
(Qwen3 14B, Ministral 3 8B) until a Hugging Face token is available.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-inkling")

GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
RECEIVER = "ministral3-8b"
HERE = Path(__file__).resolve().parent.parent

# Torch 2.11.0: the fast path (levels >= 1) calls private attention ops whose schemas it pins
# to Torch 2.7/2.11; Torch 2.15 changed _flash_attention_forward and install() refuses it.
# Inkling 2 Mini needs transformers >= 5.24 (its tiny-model tests pass on Torch 2.11 too).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy", "safetensors",
                    "accelerate", "tiktoken", "tokenizers")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "speculative_encoding", "/root/speculative_encoding")
    .add_local_file(HERE / "examples" / "sample_document.txt", "/root/sample_document.txt")
)
weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache}
# Read access to the gated receivers (Llama 3.1, Gemma); holds HF_TOKEN.
SECRETS = [modal.Secret.from_name("huggingface-secret")]

# Questions about examples/sample_document.txt and a substring every correct answer contains.
QUESTIONS = [
    ("Who signed the agreement for the Contractor?", "Wierzbicki"),
    ("On what date does the agreement end?", "31 March 2027"),
    ("What is the monthly base fee?", "18,400"),
    ("Within how many minutes must a technician arrive when a station stops pumping?", "90"),
    ("What is the minimum public liability insurance per claim?", "5,000,000"),
    ("Which station receives an additional visit in the middle of each month in summer?", "Pelham"),
]


# Fast-inference levels to try in order (level, compiled attention); the first that runs is
# used and failures are reported.
LEVELS = ((6, True), (3, True), (0, True), (0, False))


def _environment():
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(), "gpu_gb": round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1)}


def _plain(report: dict) -> str:
    """The report as JSON text (torch scalars become numbers): the local client has no torch
    to unpickle them. Printed too, so the container log keeps it."""

    def convert(value):
        return value.item() if hasattr(value, "item") else str(value)

    text = json.dumps(report, indent=2, default=convert)
    print(text, flush=True)
    return text


def _gb(value):
    return round(value / 1e9, 2)


def _ask(enc, item, questions, *, native=False):
    started = time.perf_counter()
    answers = enc.answer_hf(item, questions, native=native)
    seconds = round(time.perf_counter() - started, 2)
    rows = []
    for (text, expected), answer in zip(QUESTIONS, answers):
        rows.append({"question": text, "answer": answer["text"].strip()[:300],
                     "correct": expected.lower() in answer["text"].lower()})
    return {"seconds": seconds, "correct": sum(row["correct"] for row in rows),
            "of": len(rows), "rows": rows}


def _encode_and_answer(enc, document, report, *, attempts_levels):
    """Encode and answer, falling back to slower fast-inference levels if a level fails on
    this GPU (the Triton kernels were tuned on H100/B200)."""

    import torch

    from speculative_encoding import encode as E

    questions = [enc.question(text, max_tokens=64) for text, _ in QUESTIONS]
    for level, compiled in attempts_levels:
        name = f"{level}{'+compile' if compiled else ''}"
        try:
            enc.level = enc.direction.level = level
            E.set_executor(enc.translator, level, compiled)
            torch.cuda.synchronize()
            started = time.perf_counter()
            doc = enc.encode(document, questions=questions)
            torch.cuda.synchronize()
            report["encode"] = {"level": name, "seconds": round(time.perf_counter() - started, 2),
                                "doc_tokens": doc.full.doc_tokens,
                                "cache_mib": round(doc.full.bytes / 2**20, 1)}
            break
        except Exception as error:  # noqa: BLE001 - recorded, next level
            report.setdefault("level_failures", {})[name] = f"{type(error).__name__}: {error}"[:500]
    else:
        raise RuntimeError(f"every fast-inference level failed: {report['level_failures']}")
    report["translated"] = _ask(enc, doc.full, questions)
    report["native"] = _ask(enc, doc.full, questions, native=True)
    report["gpu_peak_gb"] = _gb(torch.cuda.max_memory_allocated())
    return doc


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60,
              memory=131072)
def env_check(source: str = "qwen3-14b", target: str = RECEIVER) -> str:
    """Step 1: the released translator on one ungated pair, on this GPU and library stack,
    against the target reading the document natively."""

    import torch

    from speculative_encoding import checkpoints
    from speculative_encoding.api import SpeculativeEncoder

    report = {"job": "env_check", "pair": [source, target], **_environment()}
    started = time.perf_counter()
    found = checkpoints.resolve(source, target)
    hf_cache.commit()
    report["checkpoint"] = {"revision": found.revision, "files": found.files,
                            "seconds": round(time.perf_counter() - started, 1)}
    started = time.perf_counter()
    enc = SpeculativeEncoder.from_pretrained(found.checkpoint, source, target, device="cuda",
                                             level=0)  # LEVELS picks the level
    hf_cache.commit()
    report["load_seconds"] = round(time.perf_counter() - started, 1)
    report["target_check"] = enc.target.check_report
    report["gpu_after_load_gb"] = _gb(torch.cuda.memory_allocated())
    document = Path("/root/sample_document.txt").read_text()
    _encode_and_answer(enc, document, report, attempts_levels=LEVELS)
    return _plain(report)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60,
              memory=131072)
def inkling_smoke(target: str = RECEIVER, repeat: int = 7) -> str:
    """Step 3: Inkling 2 Mini as an added, untrained source (random input maps, shared
    blocks and the target's head from the released checkpoint). Answers are expected to be
    wrong; the job measures that the path runs, memory and time, and the prefill at the
    8k-token training length (the sample repeated ``repeat`` times)."""

    import torch
    from transformers import AutoTokenizer

    from speculative_encoding import checkpoints, looped
    from speculative_encoding.api import SpeculativeEncoder

    report = {"job": "inkling_smoke", "pair": [LOOPED, target], **_environment()}
    started = time.perf_counter()
    source = looped.load_looped(INKLING_DIR, None, device="cuda", name=LOOPED)
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))
    report["inkling"] = {"load_seconds": round(time.perf_counter() - started, 1),
                         "gpu_gb": _gb(torch.cuda.memory_allocated()),
                         "check": source.check_report,
                         "geometry": dataclasses.asdict(source.source_geometry())}

    found = checkpoints.resolve("qwen3-14b", target)  # the milestone; Inkling is added below
    translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[target])
    references = checkpoints.checkpoint_states(found.checkpoint)
    report["reference_states"] = {key: list(value.shape) for key, value in references.items()}
    checkpoints.add_source(translator, LOOPED, source.source_geometry(), state_init="depth_mean",
                           references=references, generator=torch.Generator().manual_seed(0))
    report["new_source_parameters"] = sum(
        value.numel() for value in checkpoints.source_state(translator, LOOPED).values())
    enc = SpeculativeEncoder(translator, LOOPED, target, device="cuda", level=0,
                             models={LOOPED: (source, tokenizer)})
    hf_cache.commit()
    report["gpu_after_load_gb"] = _gb(torch.cuda.memory_allocated())
    document = Path("/root/sample_document.txt").read_text()
    _encode_and_answer(enc, document, report, attempts_levels=LEVELS)

    # Prefill and translation at about the training length (8k target tokens).
    long_document = "\n\n".join([document] * repeat)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    rows = enc.source_rows(long_document)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - started
    started = time.perf_counter()
    doc = enc.encode(long_document, source_rows=rows)
    torch.cuda.synchronize()
    report["long"] = {"source_tokens": int(rows.shape[0]), "rows_gb": _gb(rows.numel() * 2),
                      "inkling_prefill_seconds": round(prefill, 2),
                      "translate_seconds": round(time.perf_counter() - started, 2),
                      "doc_tokens": doc.full.doc_tokens,
                      "gpu_peak_gb": _gb(torch.cuda.max_memory_allocated())}
    return _plain(report)


@app.function(image=image, secrets=SECRETS, timeout=5 * 60)
def hf_access() -> str:
    """Which token variables the secret sets (names only) and whether the token can read
    each gated catalog receiver."""

    import os

    from huggingface_hub import HfApi

    from speculative_encoding.models import CATALOG

    names = sorted(key for key in os.environ if "HF" in key or "HUGGING" in key)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    report = {"job": "hf_access", "variables": names, "access": {}}
    if token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = token
    for key in ("llama31-8b", "gemma3-12b", "gemma4-12b", "ministral3-14b", "qwen35-9b"):
        spec = CATALOG[key]
        try:
            HfApi(token=token).auth_check(spec.hf_id)
            report["access"][key] = "ok"
        except Exception as error:  # noqa: BLE001 - reported
            report["access"][key] = type(error).__name__
    return _plain(report)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=SECRETS, timeout=60 * 60,
              memory=131072)
def inkling_target_check(tokens: int = 512, header: int = 16, continuation: int = 32,
                         tails: str = "0,4,16") -> str:
    """Inkling 2 Mini as a target: its cache written from its own attention inputs (bf16)
    against its native cache and continuation (``LoopedTarget.target_check``)."""

    import torch

    from speculative_encoding import looped
    from speculative_encoding.looped_target import LoopedTarget

    started = time.perf_counter()
    source = looped.load_looped(INKLING_DIR, None, device="cuda", name=LOOPED, check=False)
    target = LoopedTarget(source.model, LOOPED, check=False)
    report = {"job": "inkling_target_check", **_environment(),
              "geometry": dataclasses.asdict(target.target_geometry())}
    report["check"] = target.target_check(tokens=tokens, header=header,
                                          continuation=continuation,
                                          tails=tuple(int(t) for t in tails.split(",")))
    report["gpu_peak_gb"] = _gb(torch.cuda.max_memory_allocated())
    report["seconds"] = round(time.perf_counter() - started, 1)
    return _plain(report)


def _save(text: str) -> None:
    report = json.loads(text)
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    path = out / f"{report['job']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"saved {path}")


@app.local_entrypoint()
def run_target_check(tokens: int = 512):
    _save(inkling_target_check.remote(tokens))


@app.local_entrypoint()
def run_hf_access():
    _save(hf_access.remote())


@app.local_entrypoint()
def run_env_check(source: str = "qwen3-14b", target: str = RECEIVER):
    _save(env_check.remote(source, target))


@app.local_entrypoint()
def run_inkling_smoke(target: str = RECEIVER, repeat: int = 7):
    _save(inkling_smoke.remote(target, repeat))
