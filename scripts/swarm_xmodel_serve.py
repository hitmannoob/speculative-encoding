"""One receiver's swarm workload in one vLLM process: text arm vs translation inside vLLM.

Runs in the repo's vLLM environment (started by ``scripts/swarm_xmodel.py``). vLLM serves the
receiver with ``CrossModelKVConnector``; the translator (with Inkling 2 Mini's source weights)
shares the GPU and ``VLLMCacheWriter`` projects its decoder states directly through vLLM's own
already-loaded ``input_layernorm``, K/V slice of ``qkv_proj``, optional ``k_norm``, and
``rotary_emb`` (no duplicate Hugging Face receiver model, no wasted Q/O projections).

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
    parser.add_argument("--vllm-memory", type=float, default=0.65)
    parser.add_argument("--decode-chunk", type=int, default=8192)
    parser.add_argument("--write-chunk", type=int, default=4096)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from speculative_encoding import checkpoints
    from speculative_encoding import encode as E
    from speculative_encoding import models as se_models
    from speculative_encoding import prompts as P
    from speculative_encoding.encode import EncodedMemory
    from speculative_encoding.serving import vllm_connector as VC
    from speculative_encoding.serving.vllm_engine import llm_kwargs
    from speculative_encoding.serving.vllm_writer import VLLMCacheWriter

    folder, receiver = Path(args.folder), args.receiver
    spec = json.loads(Path(args.engine).read_text())
    docs = json.loads((folder / "docs.json").read_text())
    device = torch.device("cuda")
    config = {**P.SERVING_CONFIG, "name": P.SERVING_ARM}

    # vLLM first (it sizes its KV cache from the free memory); evict_after_load frees each
    # prefix from STORE once copied into vLLM's paged KV blocks so peak VRAM stays bounded.
    llm = LLM(**llm_kwargs(spec, max_model_len=args.max_model_len,
                           gpu_memory_utilization=args.vllm_memory,
                           **VC.engine_overrides(receiver, hybrid=False, evict_after_load=True)))
    vllm_tokenizer_eos = list(spec["eos_token_ids"])

    # Lightweight HF tokenizer only (no HF receiver weights loaded).
    tokenizer = se_models.load_tokenizer(receiver)

    state = torch.load(Path("/runs") / docs["inkling_state"], map_location="cpu")
    state = state.get("source", state)
    found = checkpoints.resolve("qwen3-14b", receiver)
    translator = checkpoints.load_checkpoint(found.checkpoint, sources=[], targets=[receiver])
    checkpoints.add_source(translator, LOOPED, checkpoints.SourceGeometry(49, 2304))
    checkpoints.load_source_state(translator, LOOPED, state)
    translator = translator.to(device).eval().requires_grad_(False)
    direction = E.Direction(translator, LOOPED, receiver, level=0, graphs=False,
                            max_graph_tokens=0)

    # vLLM-native K/V-only writer reuses vLLM's own weights directly on GPU.
    writer = VLLMCacheWriter.from_llm(llm, head=translator.head(receiver), chunk=args.write_chunk)

    memories = {}
    for name in docs["documents"]:
        mem = EncodedMemory.load(folder / f"mem-{name}.safetensors")
        # Pin in host RAM so H2D transfer during translate() uses full PCIe DMA bandwidth
        # instead of pageable/mmapped FUSE page faults.
        mem.memory = mem.memory.contiguous().pin_memory()
        memories[name] = mem

    # Pre-capture native header KV once on the main thread for every distinct header, and keep
    # the target's rendered tokens/spans so translate() does not re-tokenize the document.
    groups = {}
    rendered_by_key = {}
    for name, info in docs["documents"].items():
        memory = memories[name]
        row = P.chat_row("xmodel", name, memory.document, question="", role=memory.role)
        rendered = P.render(tokenizer, row)
        rendered_by_key[VC.document_key(memory.document)] = rendered
        writer.cache_header(llm, rendered.header_ids)
        prefix_ids = list(rendered.header_ids) + list(rendered.doc_ids)
        questions = [P.render_question(tokenizer, q, max_tokens=32, answer=a, model=receiver)
                     for q, a in info["questions"]]
        group = "W" if name.startswith("W") else name.split("-")[0]
        groups.setdefault(group, {})[name] = {"prefix_ids": prefix_ids, "questions": questions,
                                              "doc_tokens": len(rendered.doc_ids),
                                              "memory": memory, "rendered": rendered}

    stats = {"translated": 0, "translate_s": 0.0, "sample_s": 0.0,
             "decoder_s": 0.0, "writer_s": 0.0}

    def translate(entry, source, memory, target):
        """The full translated prefix of ``memory`` for ``target``, on the GPU:
        ``[layers, 2, header + document tokens, kv_heads, head_dim]``."""

        began = time.perf_counter()
        target_rendered = rendered_by_key.get(entry.key) if entry is not None else None
        sample = memory.sample(tokenizer, config, target_rendered=target_rendered)
        sampled = time.perf_counter()
        doc = P.document_tensors(sample, None, writer, device)
        states = E.decode_states(direction, doc, args.decode_chunk, memory=memory.memory)
        torch.cuda.synchronize(device)
        decoded = time.perf_counter()
        header_kv = writer.get_header(sample.target.header_ids)
        prefix = writer.write_document(states, doc.target_positions, header_kv)
        torch.cuda.synchronize(device)
        ended = time.perf_counter()
        stats["translated"] += 1
        stats["sample_s"] += sampled - began
        stats["decoder_s"] += decoded - sampled
        stats["writer_s"] += ended - decoded
        stats["translate_s"] += ended - began
        return prefix

    # Fast-inference level: the paper's, else slower ones (compiled in this thread first).
    level = "0"
    for lv, compiled in ((6, True), (3, True), (0, True), (0, False)):
        try:
            E.set_executor(translator, lv, compiled)
            direction.level = lv
            translate(None, LOOPED, memories["W-0"], receiver)
            level = f"{lv}{'+compile' if compiled else ''}"
            break
        except Exception:  # noqa: BLE001 - next level
            continue
    stats.update(translated=0, translate_s=0.0, sample_s=0.0, decoder_s=0.0, writer_s=0.0)
    VC.REGISTRY.translate = translate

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

    report = {"receiver": receiver, "gpu": torch.cuda.get_device_name(0),
              "translator_level": level, "writer": "vllm_native", "groups": {}}
    for group in ["W"] + sorted(g for g in groups if g != "W"):
        items = groups[group]
        text_s, text_out = run("text", items)  # nothing registered yet: vLLM prefills
        keys = {}
        for name, item in items.items():
            key = VC.add_document_for_targets(item["memory"].document, {receiver: tokenizer})
            VC.REGISTRY.add_memory(key, LOOPED, item["memory"])
            keys[name] = key
        before = (stats["translated"], stats["translate_s"], stats["sample_s"],
                  stats["decoder_s"], stats["writer_s"])
        xmodel_s, xmodel_out = run("xmodel", items)
        translated = stats["translated"] - before[0]
        translate_s = stats["translate_s"] - before[1]
        sample_s = stats["sample_s"] - before[2]
        decoder_s = stats["decoder_s"] - before[3]
        writer_s = stats["writer_s"] - before[4]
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
            "translated": translated,
            "translate_seconds_inside": round(translate_s, 3),
            "sample_seconds_inside": round(sample_s, 3),
            "decoder_seconds_inside": round(decoder_s, 3),
            "writer_seconds_inside": round(writer_s, 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "text_correct": correct["text"], "xmodel_correct": correct["xmodel"], "rows": rows}
        print(json.dumps({group: {k: v for k, v in report["groups"][group].items()
                                  if k != "rows"}}), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
