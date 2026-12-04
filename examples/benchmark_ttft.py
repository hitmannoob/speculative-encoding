"""Time to first token on one GPU: the target prefilling a document itself (native) vs the
target answering from the translated cache of another model's reading (the paper's metric).

Done ahead of time, outside every timer (the method's premise): the source model reads the
document and the translator's encoder runs over it (``encode_memory``; it depends only on the
source, so one memory serves every target), the memory stays on the GPU, and the document is
tokenized for the target (its time is reported as ``target_tokenize_s``). Timed:

* translation: ``encode(memory=..., prefix_device="cuda")``, end to end (CPU prep, translator
  decoder and output head, the cache write), prefix left on the GPU. ``--released`` also times
  the cache write the first release used (``ModelInterface.write_prefix``: the target's whole
  decoder over the document) and reports how far the two prefixes differ;
* vLLM, one request with ``max_tokens=1`` and a fresh cache salt per run: native = document +
  question with a cold prefix cache; injected = the translated prefix (on the GPU) injected by
  the KV connector + the question.

Speedup = native / (translation + injected). Medians after one warm-up run each.

    uv run python examples/benchmark_ttft.py --source ministral3-8b --target qwen3-14b \\
        --document book.txt --tokens 32768,131072 --released --out ttft.json

The fast-inference switches of ``settings.py`` (``PMT_FAST_*``) apply as usual; their defaults
are the paper's timing settings.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speculative_encoding import checkpoints, settings  # noqa: E402
from speculative_encoding import encode as E  # noqa: E402
from speculative_encoding import prompts as se_prompts  # noqa: E402
from speculative_encoding.api import SpeculativeEncoder  # noqa: E402

QUESTION = "Who is the main character, and what happens to them?"


def timed(function, runs, warmup=3):
    """``function()`` ``warmup`` times (compiles and autotunes each shape), then ``runs``
    synchronized timings (seconds)."""

    for _ in range(warmup):
        function()
    seconds = []
    for _ in range(runs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        del result
    return seconds


def summary(seconds):
    # min_s: the paper's statistic (the fastest timed run); median_s: ours.
    return {"median_s": statistics.median(seconds), "min_s": min(seconds),
            "runs_s": [round(s, 4) for s in seconds]}


def rel_rms(a, b):
    """Relative RMS difference of two prefixes, one layer at a time (a 128k prefix in FP32 would
    not fit beside the model). Hybrid dicts: K/V on the rows both keep (sliding layers keep the
    last window; HF's cache one row fewer), conv and recurrent states."""

    if torch.is_tensor(a):
        pairs = [(a[layer], b[layer]) for layer in range(a.shape[0])]
    else:
        pairs = []
        for index, kv in a["kv"].items():
            n = min(kv.shape[1], b["kv"][index].shape[1])
            pairs.append((kv[:, -n:], b["kv"][index][:, -n:]))
        pairs += [(a[part][index], b[part][index]) for part in ("conv", "ssm") for index in a[part]]
    num = den = 0.0
    for x, y in pairs:
        x, y = x.float(), y.to(x.device).float()
        num += float((x - y).square().sum())
        den += float(y.square().sum())
    return (num / max(den, 1e-30)) ** 0.5


def stages(enc, memory):
    """``encode(memory=...)``'s steps timed one by one (seconds; synchronized): where the
    translation time goes."""

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    out, device = {}, enc.device
    started = clock()
    sample = memory.sample(enc.target_tokenizer, enc.config)
    out["sample_s"] = clock() - started
    started = clock()
    doc = se_prompts.document_tensors(sample, None, enc.reader, device)
    out["document_tensors_s"] = clock() - started
    started = clock()
    states = E.decode_states(enc.direction, doc, enc.chunk, memory=memory.memory)
    out["decode_states_s"] = clock() - started
    header = list(sample.target.header_ids)
    started = clock()
    header_part = enc._header(header, "inputs" if enc.hybrid else "kv")  # cached after the first call
    out["header_s"] = clock() - started
    head, writer = enc.translator.head(enc.target_key), enc.kv_writer
    out["head_s"] = out["writer_s"] = 0.0
    if enc.hybrid:
        started = clock()
        enc.writer.start(*header_part, len(header) + states.shape[0])
        out["writer_s"] += clock() - started
        for first in range(0, states.shape[0], enc.chunk):
            last = min(states.shape[0], first + enc.chunk)
            started = clock()
            with settings.autocast(device):
                hidden = head(states[first:last])
            out["head_s"] += clock() - started
            started = clock()
            enc.writer.add(hidden, doc.target_positions[first:last].to(device))
            out["writer_s"] += clock() - started
            del hidden
        started = clock()
        prefix = enc.writer.finish()
        out["cat_s"] = clock() - started
        del prefix
    elif writer is not None:
        header_kv = header_part
        empty = tuple(part[..., :0, :] for part in header_kv)
        parts = []
        for first in range(0, states.shape[0], enc.write_chunk):
            last = min(states.shape[0], first + enc.write_chunk)
            started = clock()
            with settings.autocast(device):
                hidden = head(states[first:last])
            out["head_s"] += clock() - started
            started = clock()
            parts.append(writer.prefix(hidden, doc.target_positions[first:last].to(device),
                                       header_kv if first == 0 else empty))
            out["writer_s"] += clock() - started
            del hidden
        started = clock()
        prefix = torch.cat(parts, dim=2)
        out["cat_s"] = clock() - started
        del parts, prefix
    del states, doc
    settings.empty_cache(device)
    return out


def paper_region(enc, memory):
    """The paper's timed region (``translate_on_gpu`` in the paper's eval script): translator
    decoder, output head and the cache writer over the document's chunks, with the document
    tensors, header and encoder memory prepared before the timer and the chunks left unjoined.
    Returns a function to time."""

    device = enc.device
    sample = memory.sample(enc.target_tokenizer, enc.config)
    doc = se_prompts.document_tensors(sample, None, enc.reader, device)
    header = list(sample.target.header_ids)
    header_part = enc._header(header, "inputs" if enc.hybrid else "kv")
    head = enc.translator.head(enc.target_key)

    def run():
        states = E.decode_states(enc.direction, doc, enc.chunk, memory=memory.memory)
        if enc.hybrid:
            enc.writer.start(*header_part, len(header) + states.shape[0])
            step = enc.chunk
        else:
            empty, parts, step = tuple(part[..., :0, :] for part in header_part), [], enc.write_chunk
        for first in range(0, states.shape[0], step):
            last = min(states.shape[0], first + step)
            with settings.autocast(device):
                hidden = head(states[first:last])
            positions = doc.target_positions[first:last].to(device)
            if enc.hybrid:
                enc.writer.add(hidden, positions)
            else:
                parts.append(enc.kv_writer.prefix(hidden, positions,
                                                  header_part if first == 0 else empty))
            del hidden
        return enc.writer.finish() if enc.hybrid else parts

    return run


def translate(enc, document, args):
    """Translation timings for one document; returns the record and the served prefix (CPU)."""

    # Ahead of time, as a server does: source prefill + translator encoder, the memory kept on
    # the GPU, and the document's target-side tokenization (timed, reported apart).
    memory = enc.encode_memory(document).to(enc.device)
    started = time.perf_counter()
    sample = memory.sample(enc.target_tokenizer, enc.config)
    record = {"target_tokenize_s": time.perf_counter() - started,
              "memory_gb": memory.bytes / 1e9, "source_doc_tokens": len(sample.source.doc_ids)}
    fast = lambda: enc.encode(memory=memory, prefix_device="cuda")  # noqa: E731
    record["translation"] = summary(timed(fast, args.runs))
    # The decoder alone (the translator's share of the translation).
    sample = memory.sample(enc.target_tokenizer, enc.config)
    doc = se_prompts.document_tensors(sample, None, enc.reader, enc.device)
    split = {}
    E.decode_states(enc.direction, doc, enc.chunk, split, memory=memory.memory)
    record["decoder_s"] = split["decoder_s"]
    del doc
    stages(enc, memory)  # warm
    record["stages"] = stages(enc, memory)
    if enc.kv_writer is not None or enc.hybrid:
        record["paper_region"] = summary(timed(paper_region(enc, memory), args.runs))
    item = fast().full
    record.update(doc_tokens=item.doc_tokens, prefix_tokens=len(item.prefix_ids),
                  writer=("HybridWriter" if enc.hybrid else
                          "KVWriter" if enc.kv_writer is not None else "write_prefix"))
    if args.released and record["writer"] != "write_prefix":
        enc.fast_write = False
        try:
            record["released_translation"] = summary(timed(fast, args.released_runs, warmup=1))
            reference = fast().full.prefix
            record["released_prefix_rel_rms"] = rel_rms(item.prefix, reference)
            del reference
        finally:
            enc.fast_write = True
    prefix, ids = E.prefix_to(item.prefix, "cpu"), list(item.prefix_ids)
    del item, memory
    settings.empty_cache(enc.device)
    return record, prefix, ids


def first_token(engine, ids, salt, inject=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    extra = None if inject is None else {"kv_transfer_params": {"inject": inject[0], "tokens": inject[1]}}
    params = SamplingParams(temperature=0.0, max_tokens=1, extra_args=extra)
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = engine.llm.generate([TokensPrompt(prompt_token_ids=ids, cache_salt=salt)], params,
                                 use_tqdm=False)[0]
    seconds = time.perf_counter() - started
    return seconds, {"token": list(output.outputs[0].token_ids), "cached_tokens": output.num_cached_tokens}


def serve(engine, record, prefix, prefix_ids, after_ids, runs):
    """Native and injected TTFT for one document (first run of each discarded)."""

    tokens, ids = len(prefix_ids), prefix_ids + after_ids
    tag = f"{tokens}-{time.time_ns()}"
    native, injected = [], []
    for run in range(runs + 1):
        seconds, out = first_token(engine, ids, f"native-{tag}-{run}")
        native.append(seconds)
    record["native_ttft"], record["native_last"] = summary(native[1:]), out
    name = f"bench-{tag}"
    engine.connector.STORE[name] = E.prefix_to(prefix, "cuda")  # on the GPU before any timer
    torch.cuda.synchronize()
    try:
        for run in range(runs + 1):
            seconds, out = first_token(engine, ids, f"translated-{tag}-{run}", (name, tokens))
            injected.append(seconds)
    finally:
        engine.connector.STORE.pop(name, None)
    record["injected_ttft"], record["injected_last"] = summary(injected[1:]), out
    total = record["translation"]["median_s"] + record["injected_ttft"]["median_s"]
    record["translated_ttft_s"] = total
    record["speedup"] = record["native_ttft"]["median_s"] / total
    # The paper's statistic: the fastest timed translation (TTFTs: medians, as here).
    record["speedup_paper_statistic"] = record["native_ttft"]["median_s"] / (
        record["translation"]["min_s"] + record["injected_ttft"]["median_s"])
    if "paper_region" in record:  # the paper's timed region and statistic
        record["speedup_paper_region"] = record["native_ttft"]["median_s"] / (
            record["paper_region"]["min_s"] + record["injected_ttft"]["median_s"])
    if "released_translation" in record:
        released = record["released_translation"]["median_s"] + record["injected_ttft"]["median_s"]
        record["released_speedup"] = record["native_ttft"]["median_s"] / released


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--document", required=True, help="a long text file; cut to each length")
    parser.add_argument("--tokens", default="32768,131072", help="document lengths in target tokens")
    parser.add_argument("--checkpoint", default="hf", help="'hf' (the released checkpoint) or a folder")
    parser.add_argument("--runs", type=int, default=5, help="timed translation runs")
    parser.add_argument("--released", action="store_true", help="also time the write_prefix cache write")
    parser.add_argument("--released-runs", type=int, default=3)
    parser.add_argument("--ttft-runs", type=int, default=3, help="timed vLLM requests per arm")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--out", default=None, help="write the records here (JSON)")
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint == "hf":
        found = checkpoints.resolve(args.source, args.target)
        checkpoint = found.checkpoint
    enc = SpeculativeEncoder.from_pretrained(checkpoint, args.source, args.target, device="cuda")
    tokenizer = enc.target_tokenizer
    text_ids = tokenizer(Path(args.document).read_text(), add_special_tokens=False).input_ids
    after_ids = list(enc.question(QUESTION, max_tokens=1).after_ids)
    env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "settings": dataclasses.asdict(settings.current()), "level": enc.level,
           "source": args.source, "target": args.target}
    try:
        import vllm

        env["vllm"] = vllm.__version__
    except ImportError:
        pass
    print("BENCH env " + json.dumps(env), flush=True)
    records, prefixes = [], []
    for length in [int(value) for value in args.tokens.split(",")]:
        if len(text_ids) < length:
            raise SystemExit(f"--document has {len(text_ids)} target tokens, fewer than {length}")
        record, prefix, prefix_ids = translate(enc, tokenizer.decode(text_ids[:length]), args)
        print("BENCH translation " + json.dumps(record), flush=True)
        records.append(record)
        prefixes.append((prefix, prefix_ids))
    engine_spec = dict(enc.engine)
    enc.release()

    from speculative_encoding.serving.vllm_engine import VLLMEngine

    longest = max(len(ids) for _, ids in prefixes) + len(after_ids) + 64
    engine = VLLMEngine(engine_spec, max_model_len=longest,
                        gpu_memory_utilization=args.gpu_memory_utilization)
    first_token(engine, after_ids, "warm-up")
    for record, (prefix, prefix_ids) in zip(records, prefixes):
        serve(engine, record, prefix, prefix_ids, after_ids, args.ttft_runs)
        print("BENCH result " + json.dumps(record), flush=True)
    engine.close()
    print(f"{'tokens':>8} {'native':>8} {'translate':>10} {'(min)':>8} {'decoder':>8} {'inject':>8}"
          f" {'speedup':>8} {'(min)':>8} {'region':>8} {'(x)':>7} {'released':>9}")
    for r in records:
        print(f"{r['doc_tokens']:>8} {r['native_ttft']['median_s']:>8.3f} "
              f"{r['translation']['median_s']:>10.3f} {r['translation']['min_s']:>8.3f} "
              f"{r['decoder_s']:>8.3f} {r['injected_ttft']['median_s']:>8.3f} {r['speedup']:>7.2f}x"
              f" {r['speedup_paper_statistic']:>7.2f}x"
              f" {r.get('paper_region', {}).get('min_s', float('nan')):>8.3f}"
              f" {r.get('speedup_paper_region', float('nan')):>6.2f}x"
              f" {r.get('released_speedup', float('nan')):>8.2f}x")
    if args.out:
        Path(args.out).write_text(json.dumps({"env": env, "records": records}, indent=1))


if __name__ == "__main__":
    main()
