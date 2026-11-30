"""Serve one receiver's swarm workload with vLLM, text arm and translated arm, batched and timed.

Runs inside the repo's vLLM environment (``uv sync --extra vllm``), started by
``scripts/swarm_loadtest.py``. The folder holds ``EncodedDocument.save`` items named
``L<tokens>-d<i>`` (and ``W-0``, a warm-up) for one receiver.

For each length group, both arms answer every question of every document:

* **text**: the document's prompt ids, prefilled by vLLM (prefix caching on, salt per arm);
* **translated**: the same ids with the translated prefix injected by the repo's
  ``TranslatedKVConnector`` (``kv_transfer_params``), so vLLM skips the document's prefill.

Each arm sends the first question of every document together (each computes or injects its
document once), then all remaining questions together (they hit the prefix cache). Wall time is
measured around those ``generate`` calls; prefixes are loaded into ``STORE`` before timing.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch


def grade(reply: str, gold: str) -> dict:
    from speculative_encoding import prompts as P

    em = float(P.normalize_text(reply) == P.normalize_text(gold))
    f1 = P.token_f1(reply, gold)
    return {"correct": bool(em or f1 >= 0.5), "em": em, "f1": round(f1, 4)}


def run_arm(engine, arm, items, stop_ids):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    firsts, rests = [], []
    for name, item in items.items():
        meta = item["meta"]
        extra = None
        if arm == "translated":
            extra = {"kv_transfer_params": {"inject": name, "tokens": len(meta["prefix_ids"])}}
        for index, question in enumerate(meta["questions"]):
            prompt = TokensPrompt(prompt_token_ids=list(meta["prefix_ids"])
                                  + list(question["after_ids"]), cache_salt=f"{arm}:{name}")
            params = SamplingParams(temperature=0.0, max_tokens=question.get("max_tokens", 32),
                                    stop_token_ids=stop_ids, extra_args=extra)
            (firsts if index == 0 else rests).append((name, index, prompt, params))
    outputs = {}
    started = time.perf_counter()
    for batch in (firsts, rests):
        if not batch:
            continue
        results = engine.llm.generate([b[2] for b in batch], [b[3] for b in batch],
                                      use_tqdm=False)
        for (name, index, _, _), result in zip(batch, results):
            outputs[(name, index)] = result
    seconds = time.perf_counter() - started
    return seconds, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-model-len", type=int, default=40960)
    args = parser.parse_args()

    from speculative_encoding.serving import vllm_connector
    from speculative_encoding.serving.vllm_engine import VLLMEngine

    folder = Path(args.folder)
    spec = json.loads((folder / "engine.json").read_text())
    started = time.perf_counter()
    engine = VLLMEngine(spec, max_model_len=args.max_model_len, gpu_memory_utilization=0.85)
    load_seconds = time.perf_counter() - started
    stop_ids = list(spec["eos_token_ids"])
    names = sorted(p.stem for p in folder.glob("*.json") if p.name != "engine.json")
    groups: dict[str, dict] = {}
    for name in names:
        group = "warmup" if name.startswith("W") else re.match(r"(L\d+)-", name).group(1)
        groups.setdefault(group, {})[name] = {
            "meta": json.loads((folder / f"{name}.json").read_text())}

    report = {"receiver": spec.get("model"), "engine_load_seconds": round(load_seconds, 1),
              "groups": {}}
    order = ["warmup"] + sorted(g for g in groups if g != "warmup")
    for group in order:
        items = groups[group]
        for name in items:  # in RAM before timing: STORE holds CPU tensors
            vllm_connector.STORE[name] = torch.load(folder / f"{name}.pt")
        text_seconds, text_out = run_arm(engine, "text", items, stop_ids)
        translated_seconds, translated_out = run_arm(engine, "translated", items, stop_ids)
        for name in items:
            vllm_connector.STORE.pop(name, None)
        if group == "warmup":
            continue
        rows, cached = [], {"text": 0, "translated": 0}
        for name, item in items.items():
            for index, question in enumerate(item["meta"]["questions"]):
                row = {"name": name, "question": index, "gold": question.get("answer")}
                for arm, out in (("text", text_out), ("translated", translated_out)):
                    result = out[(name, index)]
                    reply = engine.tokenizer.decode(result.outputs[0].token_ids,
                                                    skip_special_tokens=True)
                    row[arm] = {"reply": reply.strip()[:160], **grade(reply, row["gold"] or "")}
                    cached[arm] += int(result.num_cached_tokens or 0)
                rows.append(row)
        docs = len(items)
        report["groups"][group] = {
            "documents": docs, "questions": len(rows),
            "doc_tokens": round(sum(i["meta"]["doc_tokens"] for i in items.values()) / docs),
            "text_seconds": round(text_seconds, 3),
            "translated_seconds": round(translated_seconds, 3),
            "text_correct": sum(r["text"]["correct"] for r in rows),
            "translated_correct": sum(r["translated"]["correct"] for r in rows),
            "cached_tokens": cached, "rows": rows}
    engine.close()
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({g: {k: v for k, v in r.items() if k != "rows"}
                      for g, r in report["groups"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
