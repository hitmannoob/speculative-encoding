"""Encode swarm documents with Inkling 2 Mini running inside vLLM (``VLLMLoopedSource``).

Invoked inside the ``vllm/vllm-openai:inkling-2-mini`` container (Python 3.14) by
``scripts/swarm_xmodel.py::encode_memories_vllm``. Reads ``raw_docs.json`` (list of
``[doc_name, text, qa_pairs]``), captures all 49 Inkling hidden streams via ``VLLMLoopedSource``
at ~1.7s per 32k doc, runs the trained Inkling source encoder, and saves ``mem-<doc>.safetensors``
plus ``docs.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from speculative_encoding import checkpoints, encode as E, looped, prompts as P
from speculative_encoding.serving.vllm_looped import VLLMLoopedSource
from speculative_encoding.translator.model import SourceGeometry

INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--inkling-state", required=True)
    parser.add_argument("--receiver", default="qwen3-14b")
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--chunk", type=int, default=8192)
    args = parser.parse_args()

    folder = Path(args.folder)
    raw_docs = json.loads((folder / "raw_docs.json").read_text())

    t_load = time.perf_counter()
    source = VLLMLoopedSource.from_pretrained(
        INKLING_DIR,
        name=LOOPED,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
        seed=0,
    )
    tokenizer = looped.patch_chat_template(AutoTokenizer.from_pretrained(INKLING_DIR))

    found = checkpoints.resolve("qwen3-14b", args.receiver)
    translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[])
    checkpoints.add_source(translator, LOOPED, SourceGeometry(49, 2304))
    saved = torch.load(Path("/runs") / args.inkling_state, map_location="cpu")
    checkpoints.load_source_state(translator, LOOPED, saved.get("source", saved))
    translator = translator.to("cuda").eval().requires_grad_(False)

    # Enable fast compiled translator encoder if available, else eager level 0
    encoder_level = "0"
    for level, compiled in ((6, False), (3, False), (0, False)):
        try:
            E.set_executor(translator, level, compiled)
            encoder_level = f"{level}{'+compile' if compiled else ''}"
            break
        except Exception:
            continue

    direction = SimpleNamespace(translator=translator, source=LOOPED, rows_dtype=source.dtype)
    load_s = round(time.perf_counter() - t_load, 2)
    print(json.dumps({
        "vllm_inkling_loaded_s": load_s,
        "encoder_level": encoder_level,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }), flush=True)

    # Warmup vLLM kernels on a short dummy prompt so W-0 / L8192 timings are steady-state
    source.source_rows_host([1, 2], [100] * 512, "cuda")

    report = {
        "sender_backend": "vllm",
        "gpu": torch.cuda.get_device_name(0),
        "inkling_state": args.inkling_state,
        "encoder_level": encoder_level,
        "load_seconds": load_s,
        "documents": {},
    }

    for doc_name, text, qa in raw_docs:
        row = P.chat_row("api", doc_name, text, question="", role="system")
        doc_text = row["document"]
        rendered = P.render(tokenizer, row, document=doc_text, target_text=None)
        header_ids = list(rendered.header_ids)
        doc_ids = list(rendered.doc_ids)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        host_rows = source.source_rows_host(header_ids, doc_ids, "cuda")
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        sample = SimpleNamespace(row=row, source=rendered)
        memory = E.build(direction, sample, doc_text, host_rows, chunk=args.chunk, device="cuda")
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        memory.save(folder / f"mem-{doc_name}.safetensors", dtype=torch.bfloat16)
        t3 = time.perf_counter()

        entry = {
            "source_tokens": int(memory.memory.shape[0]),
            "questions": qa,
            "sender_read_s": round(t1 - t0, 3),
            "encoder_s": round(t2 - t1, 3),
            "save_s": round(t3 - t2, 3),
            "sender_read_and_encode_s": round(t2 - t0, 3),
        }
        report["documents"][doc_name] = entry
        print(json.dumps({doc_name: {k: v for k, v in entry.items() if k != "questions"}}),
              flush=True)

    report["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (folder / "docs.json").write_text(json.dumps(report, indent=2))
    source.close()


if __name__ == "__main__":
    main()
