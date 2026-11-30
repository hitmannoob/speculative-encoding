"""One receiver's swarm workload in one vLLM process: text arm vs translation inside vLLM.

Runs in the repo's vLLM environment (started by ``scripts/swarm_xmodel.py``). vLLM serves the
receiver with ``CrossModelKVConnector``; the translator (with Inkling 2 Mini's source weights) and
a Hugging Face copy of the receiver (its K/V projections write the cache) share the GPU. For each
document, Inkling's stored ``EncodedMemory`` is registered; a request whose prompt starts with
that document's ids makes the connector translate it on a background thread and copy the prefix
GPU to GPU into vLLM's blocks.

Per length group: the **text** arm runs first, before the group's documents are registered (so
the connector finds nothing and vLLM prefills); then the documents are registered and the
**xmodel** arm sends the same prompts with another cache salt. Each arm sends every document's
first question together, then the rest (vLLM's prefix cache serves them). Wall time around the
``generate`` calls; one GPU for both arms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

LOOPED = "inkling2-mini"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--receiver", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--vllm-memory", type=float, default=0.45)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from speculative_encoding import checkpoints, settings
    from speculative_encoding import encode as E
    from speculative_encoding import prompts as P
    from speculative_encoding.api import SpeculativeEncoder
    from speculative_encoding.encode import EncodedMemory, prefix_from_cache
    from speculative_encoding.serving import vllm_connector as VC
    from speculative_encoding.serving.vllm_engine import llm_kwargs

    folder, receiver = Path(args.folder), args.receiver
    spec = json.loads(Path(args.engine).read_text())
    docs = json.loads((folder / "docs.json").read_text())

    # vLLM first (it sizes its KV cache from the free memory), then the translator side.
    llm = LLM(**llm_kwargs(spec, max_model_len=args.max_model_len,
                           gpu_memory_utilization=args.vllm_memory,
                           **VC.engine_overrides(receiver, hybrid=False)))
    vllm_tokenizer_eos = list(spec["eos_token_ids"])

    state = torch.load(Path("/runs") / docs["inkling_state"], map_location="cpu")
    state = state.get("source", state)
    found = checkpoints.resolve("qwen3-14b", receiver)
    translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[receiver])
    checkpoints.add_source(translator, LOOPED, checkpoints.SourceGeometry(49, 2304))
    checkpoints.load_source_state(translator, LOOPED, state)
    enc = SpeculativeEncoder(translator, LOOPED, receiver, device="cuda", level=0,
                             load_source=False, models={LOOPED: (None, None)})
    enc.chunk = 8192
    tokenizer, device = enc.target_tokenizer, enc.device
    memories = {name: EncodedMemory.load(folder / f"mem-{name}.safetensors")
                for name in docs["documents"]}
    stats = {"translated": 0, "translate_s": 0.0}

    def translate(entry, source, memory, target):
        """The full translated prefix of ``memory`` for ``target``, on the GPU:
        ``[layers, 2, header + document tokens, kv_heads, head_dim]``."""

        began = time.perf_counter()
        sample = memory.sample(tokenizer, enc.config)
        doc = P.document_tensors(sample, None, enc.reader, device)
        states = E.decode_states(enc.direction, doc, enc.chunk, memory=memory.memory)
        model, head = enc.target, enc.translator.head(target)
        header = list(sample.target.header_ids)
        cache = model.native_prefix(torch.tensor(header, device=device))
        ids = torch.tensor(sample.target.doc_ids, device=device)
        with torch.no_grad():
            for first in range(0, states.shape[0], enc.write_chunk):
                last = min(states.shape[0], first + enc.write_chunk)
                with settings.autocast(device):
                    hidden = head(states[first:last])
                cache, _ = model.write_prefix(ids[first:last], hidden.to(model.dtype), cache,
                                              doc.target_positions[first:last])
        full = prefix_from_cache(model, cache, len(header) + states.shape[0])
        prefix = torch.stack([full["kv"][layer] for layer in sorted(full["kv"])])
        torch.cuda.synchronize(device)
        stats["translated"] += 1
        stats["translate_s"] += time.perf_counter() - began
        return prefix

    # Fast-inference level: the paper's, else slower ones (compiled in this thread first).
    level = "0"
    for lv, compiled in ((6, True), (3, True), (0, True), (0, False)):
        try:
            E.set_executor(enc.translator, lv, compiled)
            enc.level = enc.direction.level = lv
            translate(None, LOOPED, memories["W-0"], receiver)
            level = f"{lv}{'+compile' if compiled else ''}"
            break
        except Exception:  # noqa: BLE001 - next level
            continue
    stats.update(translated=0, translate_s=0.0)
    VC.REGISTRY.translate = translate

    # Every document's prompt prefix (registry ids) and its questions in this receiver's tokens.
    groups = {}
    for name, info in docs["documents"].items():
        memory = memories[name]
        row = P.chat_row("xmodel", name, memory.document, question="", role=memory.role)
        rendered = P.render(tokenizer, row)
        prefix_ids = list(rendered.header_ids) + list(rendered.doc_ids)
        questions = [P.render_question(tokenizer, q, max_tokens=32, answer=a, model=receiver)
                     for q, a in info["questions"]]
        group = "W" if name.startswith("W") else name.split("-")[0]
        groups.setdefault(group, {})[name] = {"prefix_ids": prefix_ids, "questions": questions,
                                              "doc_tokens": len(rendered.doc_ids),
                                              "memory": memory}

    def run(arm, items):
        params = SamplingParams(temperature=0.0, max_tokens=32,
                                stop_token_ids=vllm_tokenizer_eos)
        firsts, rests = [], []
        for name, item in items.items():
            for index, question in enumerate(item["questions"]):
                ids = item["prefix_ids"] + list(question.after_ids)
                prompt = TokensPrompt(prompt_token_ids=ids, cache_salt=f"{arm}:{name}")
                (firsts if index == 0 else rests).append((name, index, prompt))
        results = {}
        began = time.perf_counter()
        for batch in (firsts, rests):
            if batch:
                outs = llm.generate([b[2] for b in batch], [params] * len(batch), use_tqdm=False)
                for (name, index, _), out in zip(batch, outs):
                    results[(name, index)] = out
        return time.perf_counter() - began, results

    report = {"receiver": receiver, "translator_level": level, "groups": {}}
    for group in ["W"] + sorted(g for g in groups if g != "W"):
        items = groups[group]
        text_s, text_out = run("text", items)  # nothing registered yet: vLLM prefills
        keys = {}
        for name, item in items.items():
            key = VC.add_document_for_targets(item["memory"].document, {receiver: tokenizer})
            VC.REGISTRY.add_memory(key, LOOPED, item["memory"])
            keys[name] = key
        before = stats["translated"], stats["translate_s"]
        xmodel_s, xmodel_out = run("xmodel", items)
        translated = stats["translated"] - before[0]
        translate_s = stats["translate_s"] - before[1]
        for key in keys.values():
            VC.REGISTRY.evict(key, receiver)
        if group == "W":
            continue
        rows, correct = [], {"text": 0, "xmodel": 0}
        for name, item in items.items():
            for index, question in enumerate(item["questions"]):
                row = {"name": name, "question": index, "gold": question.answer}
                for arm, outs in (("text", text_out), ("xmodel", xmodel_out)):
                    out = outs[(name, index)]
                    reply = tokenizer.decode(out.outputs[0].token_ids, skip_special_tokens=True)
                    em = float(P.normalize_text(reply) == P.normalize_text(question.answer))
                    f1 = P.token_f1(reply, question.answer)
                    ok = bool(em or f1 >= 0.5)
                    correct[arm] += ok
                    row[arm] = {"reply": reply.strip()[:160], "correct": ok,
                                "cached_tokens": int(out.num_cached_tokens or 0)}
                rows.append(row)
        report["groups"][group] = {
            "documents": len(items), "questions": len(rows),
            "doc_tokens": round(sum(i["doc_tokens"] for i in items.values()) / len(items)),
            "text_seconds": round(text_s, 3), "xmodel_seconds": round(xmodel_s, 3),
            "translated": translated, "translate_seconds_inside": round(translate_s, 3),
            "text_correct": correct["text"], "xmodel_correct": correct["xmodel"], "rows": rows}
        print(json.dumps({group: {k: v for k, v in report["groups"][group].items()
                                  if k != "rows"}}), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
