"""Serve one receiver's swarm workload with vLLM: text, translated and compressed handoffs,
batched, timed and graded.

Runs inside the repo's vLLM environment (``uv sync --extra vllm``), started by
``scripts/swarm_loadtest.py``. The folder holds ``EncodedDocument.save`` items for one receiver:
``L<tokens>-d<i>`` (a document's full translated cache with its questions), optionally
``L<tokens>-d<i>-q<k>-c<ratio>`` (one question's query-compressed cache), and ``W-0...`` (a
warm-up). For each length group:

* **text**: the full items' prompt ids, prefilled by vLLM;
* **translated**: the same ids with the full translated prefix injected (``TranslatedKVConnector``);
* **c<ratio>**: each compressed item's own prompt (header + kept tokens + question) with its
  compressed prefix injected.

Prefix caching is on; each arm has its own cache salt. The full arms send the first question of
every document together (each computes or injects its document once), then the rest together;
the compressed arm sends all its requests together. Wall time is measured around the
``generate`` calls; prefixes are loaded into ``STORE`` beforehand. ``kv_tokens_per_session`` is a
request's prompt length (what it holds in the KV cache); ``kv_capacity_tokens`` is vLLM's.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

# EncodedDocument.save names the full cache "<name>-full"; Encoded.save "<name>".
FULL = re.compile(r"^(L\d+|W)-d?\d+(?:-full)?$")
COMPRESSED = re.compile(r"^(L\d+|W)-d?\d+-q\d+-c(\d+)$")


def grade(reply: str, gold: str) -> dict:
    from speculative_encoding import prompts as P

    em = float(P.normalize_text(reply) == P.normalize_text(gold))
    f1 = P.token_f1(reply, gold)
    return {"correct": bool(em or f1 >= 0.5), "em": em, "f1": round(f1, 4)}


def run_arm(engine, salt, items, stop_ids, *, inject):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    firsts, rests, lengths = [], [], []
    for name, item in items.items():
        meta = item["meta"]
        extra = None
        if inject:
            extra = {"kv_transfer_params": {"inject": name, "tokens": len(meta["prefix_ids"])}}
        for index, question in enumerate(meta["questions"]):
            ids = list(meta["prefix_ids"]) + list(question["after_ids"])
            lengths.append(len(ids))
            prompt = TokensPrompt(prompt_token_ids=ids, cache_salt=f"{salt}:{name}")
            params = SamplingParams(temperature=0.0, max_tokens=question.get("max_tokens", 32),
                                    stop_token_ids=stop_ids, extra_args=extra)
            (firsts if index == 0 else rests).append((name, index, prompt, params))
    outputs = {}
    started = time.perf_counter()
    for batch in (firsts, rests):
        if batch:
            results = engine.llm.generate([b[2] for b in batch], [b[3] for b in batch],
                                          use_tqdm=False)
            for (name, index, _, _), result in zip(batch, results):
                outputs[(name, index)] = result
    return time.perf_counter() - started, outputs, lengths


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
    groups: dict[str, dict] = {}
    for path in sorted(folder.glob("*.json")):
        name = path.stem
        if name == "engine.json" or name == "engine" or not path.with_suffix(".pt").exists():
            continue
        meta = json.loads(path.read_text())
        if not meta.get("questions"):
            continue
        match = COMPRESSED.match(name)
        if match:
            group, arm = match.group(1), f"c{match.group(2)}"
        elif FULL.match(name):
            group, arm = FULL.match(name).group(1), "full"
        else:
            continue
        groups.setdefault(group, {}).setdefault(arm, {})[name] = {"meta": meta}

    report = {"receiver": spec.get("model"), "engine_load_seconds": round(load_seconds, 1),
              "kv_capacity_tokens": engine.capacity, "groups": {}}
    for group in ["W"] + sorted(g for g in groups if g != "W"):
        if group not in groups:
            continue
        arms_items = groups[group]
        for items in arms_items.values():
            for name in items:
                vllm_connector.STORE[name] = torch.load(folder / f"{name}.pt")
        runs = {}
        full = arms_items.get("full", {})
        if full:
            runs["text"] = (full, *run_arm(engine, "text", full, stop_ids, inject=False))
            runs["translated"] = (full, *run_arm(engine, "translated", full, stop_ids,
                                                 inject=True))
        for arm, items in arms_items.items():
            if arm != "full":
                runs[arm] = (items, *run_arm(engine, arm, items, stop_ids, inject=True))
        for items in arms_items.values():
            for name in items:
                vllm_connector.STORE.pop(name, None)
        if group == "W":
            continue
        summary = {"documents": len(full), "questions": sum(len(i["meta"]["questions"])
                                                            for i in full.values()),
                   "doc_tokens": round(sum(i["meta"]["doc_tokens"] for i in full.values())
                                       / max(1, len(full))), "arms": {}, "rows": []}
        for arm, (items, seconds, outputs, lengths) in runs.items():
            correct = 0
            for name, item in items.items():
                for index, question in enumerate(item["meta"]["questions"]):
                    result = outputs[(name, index)]
                    reply = engine.tokenizer.decode(result.outputs[0].token_ids,
                                                    skip_special_tokens=True)
                    graded = grade(reply, question.get("answer") or "")
                    correct += graded["correct"]
                    summary["rows"].append({"arm": arm, "name": name, "question": index,
                                            "gold": question.get("answer"),
                                            "reply": reply.strip()[:160], **graded})
            summary["arms"][arm] = {"seconds": round(seconds, 3), "questions": len(lengths),
                                    "correct": correct,
                                    "kv_tokens_per_session": round(sum(lengths) / len(lengths))}
        report["groups"][group] = summary
    engine.close()
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({g: r["arms"] for g, r in report["groups"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
