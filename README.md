# speculative-encoding

A source LLM reads a document once; a small shared translator turns its per-layer hidden
states into a target LLM's KV cache; an optional query-aware compressor shrinks that
cache 16x / 64x / 128x; vLLM (or Hugging Face) answers from the injected cache. One
translator covers seven models (Qwen3 14B, Qwen3.5 9B, Llama 3.1 8B, Gemma 3 12B, Gemma 4
12B, Ministral 3 8B and 14B) in all 42 directions.

## Quick start

Try the whole flow on a laptop first, in seconds and with no downloads (tiny random
models and a random translator through the real API, so the answers are noise):

```bash
uv sync
uv run python examples/quickstart_cpu.py   # --device mps on Apple silicon
```

On a Linux CUDA machine, one environment holds the translator and vLLM 0.24 (Torch 2.11,
transformers 5.23). vLLM 0.24 reads two transformers symbols that 5.23 removed; a small
patch loaded at interpreter start restores them:

```bash
uv sync --extra vllm --extra fast
uv run python -m speculative_encoding.serving.transformers_compat --install
uv run python -m speculative_encoding.serving.transformers_compat --check
```

Qwen 3.5 (as source or target) also needs its linear-attention kernels (pure Triton):

```bash
uv pip install einops fla-core==0.6.0 flash-linear-attention==0.6.0
```

Without `causal-conv1d`, Transformers runs Qwen 3.5's short convolution in PyTorch: correct, a
little slower. It has no wheel for this Torch (CUDA 13); building it needs a CUDA 13 `nvcc`.

vLLM main also works (tested at `361f362033`, nightly 0.34.1rc1, Torch 2.14, with Qwen 3, Qwen 3.5
and Gemma 3 targets), without the transformers patch (its transformers range includes 5.23):

```bash
git -C <vllm checkout> checkout 361f362033
uv venv && VLLM_USE_PRECOMPILED=1 uv pip install -e <vllm checkout> --torch-backend=auto
uv pip install transformers==5.23.0 einops fla-core==0.6.0 flash-linear-attention==0.6.0
uv pip install -e . --no-deps
```

Then run the commands below with `uv run --no-sync` (a plain `uv run` syncs back to the 0.24
lock).

The released checkpoint is
[`RampPublic/speculative-encoding`](https://huggingface.co/RampPublic/speculative-encoding)
on the Hugging Face Hub: the translator (`translator/`, all seven models) and the 128x
compressor (`compressor-128x/`). `--checkpoint hf` (the CLI's default) or
`checkpoints.resolve(source, target, ratios=[128])` (Python) downloads only one pair's
files. Any local checkpoint folder works too; its format (milestone, split or export) is
detected. The translator holds every model's weights; split a local copy once so a pair
loads only its own files (about 1.5 GB in bf16):

```bash
uv run python -m speculative_encoding.cli split path/to/translator ckpt/split
```

## Run on Baseten

`run_on_baseten.py` runs the whole pipeline on one Baseten GPU: it builds the environment
from `uv.lock`, downloads the released checkpoint, encodes a document
(`examples/sample_document.txt` by default) and answers a question with vLLM; the answers are in the job's logs. It needs a Baseten secret holding a
Hugging Face token with access to the gated models (Llama 3.1, Gemma):

```bash
HF_SECRET=<secret name> uvx truss train push run_on_baseten.py --job-name speculative-encoding-demo
```

`SOURCE`, `TARGET`, `DOCUMENT`, `DOCUMENT_URL`, `QUESTION` and `COMPRESSOR` set at push time are
passed to the job (`examples/baseten_run.sh`). `COMPRESSOR=128` also answers from a 128x
cache; use it with a long document (`DOCUMENT_URL`), since 128x of the 2k-token sample is about 16 tokens.

## Command line

```bash
uv run python -m speculative_encoding.cli encode \
  --source qwen3-14b --target llama31-8b --document contract.txt \
  --question "Who signed the agreement?" --compressor 128 \
  --out encoded/ --name contract
uv run python -m speculative_encoding.cli answer --folder encoded/ --engine vllm
uv run python -m speculative_encoding.cli answer --folder encoded/ --engine hf  # no vLLM
```

`encode` writes the full translated cache and one compressed cache per question and
ratio; `answer` answers every saved item. `--help` on each command lists the options
(metric, sampling, device, chunk size).

## Python API

```python
from speculative_encoding import checkpoints
from speculative_encoding.api import SpeculativeEncoder, answer_vllm

found = checkpoints.resolve("qwen3-14b", "llama31-8b", ratios=[128])  # or a local folder
enc = SpeculativeEncoder.from_pretrained(
    found.checkpoint, source="qwen3-14b", target="llama31-8b", compressors=found.compressors)
q = enc.question("Who signed the agreement?")
doc = enc.encode(open("contract.txt").read(), questions=[q], ratios=[128])
print(enc.answer_hf(doc.full, [q])[0]["text"])  # Hugging Face, same process
doc.save("encoded/", "contract")
enc.release()                                   # free the GPU for vLLM
answers = answer_vllm("encoded/", max_model_len=40960)          # vLLM in a subprocess
```

- **Questions.** `enc.question(text, metric="free", max_tokens=1024,
  sampling={"temperature": 0.7, "top_p": 0.9, "seed": 0})` asks a free-form question
  with no MCQ scaffolding; the sampling options travel with the saved question to both
  engines. `metric="nll", answer=reference` scores a reference text instead. It returns
  a `prompts.Question` (`.to_dict()` is the saved form; every function taking questions
  accepts either); `prompts.render_question(tokenizer, text)` renders one for any
  tokenizer, e.g. a relay's first reader.
  `hf_engine.stream(...)` yields tokens as they are produced and
  `hf_engine.continue_turn(...)` continues a conversation on the cached document;
  with `stream(..., keep_cache=True)` the last event's `result` also carries the cache it
  generated with, so a relay can capture the answer's rows from it
  (`handoff.capture_rows`, see `handoff`).
- **What the compressor kept.** Compressed items carry `kept_positions` and
  `kept_char_spans` (character spans into the string you passed) in `meta`;
  `encode(..., return_scores=True)` adds the per-token selection scores and
  `doc_char_spans` (one span per scored token, to paint the whole document),
  `return_scores=k` the top `k`; `meta["timings"]` has the selection, compression and
  cache-write seconds.
- **Controls.** `enc.answer_hf(item, native=True)` answers with the target reading the
  document itself (for a compressed item, the whole document): the baseline to show next to
  the translated or compressed answer. `cli answer --native` does the same with vLLM.
- **One source, many targets.** `MultiTargetEncoder.from_pretrained(ckpt, source,
  targets=[...])` loads the translator and source once, reads each document once and
  returns `{target: EncodedDocument}`. Questions are passed as text and rendered per
  target. See `examples/fanout.py`.
- **Chains.** `SpeculativeEncoder.from_pretrained_pairs(ckpt, [(A, B), (B, C)])` returns
  `{(source, target): encoder}` over one translator and one model pool: each model is
  loaded once and stays resident (B is the first hop's target and the second's source).
- **Token-level handoff.** `enc.encode_ids(ids, source_rows=rows)` encodes source token
  ids (e.g. a model's own generation) with rows from `handoff.capture_rows`. The
  translator was trained on document-prefill rows; rows captured in other contexts are
  plumbed exactly but their translation quality is unmeasured.
- **Saved items.** `Encoded.load(folder, name)` reads back what `save` wrote
  (`EncodedDocument.save(folder, name)`'s full cache: `Encoded.load(folder, name)` too);
  `Encoded.load_folder(folder)` reads every item.
- **Prefix algebra.** `prefix_ops` concatenates separately encoded documents, extends a
  served prefix with native tokens and truncates.
- **Where prefixes live.** `encode(..., prefix_device="cpu")` (default) returns prefixes in
  pageable CPU memory, copied through two small pinned staging buffers; `"pinned"` keeps them
  in pinned memory, which the vLLM connector uploads asynchronously (torch keeps that memory
  cached after the prefix is freed); `"cuda"` leaves them on the GPU, with no copy, for a vLLM
  engine in the same process (outside its `gpu_memory_utilization` budget).
- **FP8 KV caches.** The vLLM connector writes injected K/V through the attention backend's
  own cache writer, so `kv_cache_dtype="fp8"` (passed through `VLLMEngine(...)`'s extra
  `vllm.LLM` options) quantizes the prefix with each layer's scales. MLA backends are not
  supported.

## Speed

Time to first token, native prefill vs answering from a translated cache, with the source's reading and the
translator's encoder output done ahead of time (`encode_memory`, kept on the GPU with `memory.to("cuda")`):

| 1x H200, released translator | 32k tokens | 128k tokens |
|---|---|---|
| ministral3-8b -> qwen3-14b (full attention) | 2.17 s -> 0.45 s (4.8x) | 17.9 s -> 1.82 s (9.9x) |
| qwen3-14b -> qwen3.5-9b (gated delta) | 0.92 s -> 0.72 s (1.3x) | 4.98 s -> 2.82 s (1.8x) |

Translated = translation (fastest of 5 runs) + first token with the prefix injected into vLLM. Reproduce with
`examples/benchmark_ttft.py`, or on a Baseten GPU:

```bash
HF_SECRET=<secret> ACCELERATOR=H200 SOURCE=ministral3-8b TARGET=qwen3-14b BENCHMARK="--tokens 32768,131072" \
  uvx truss train push run_on_baseten.py --job-name speculative-encoding-ttft
```

- Full-attention targets write the cache straight from each layer's frozen K/V projections, and hybrid targets
  (Gemma 3 / 4, Qwen 3.5) stream it through their attention and gated-delta layers; neither runs the target model.
  Requests with compressed caches still build the target's HF cache, which the compressors score against.
- The fast-inference defaults are the paper's timing settings (`PMT_FAST_FUSED_GLUE`, `PMT_FAST_GLUE_TUNE`,
  `PMT_FAST_TILED_ATTENTION`; set one to `0` to turn it off). Tiled attention stays off for Ministral 3 targets.
  The first call on a new length compiles and tunes, so time from the second.
- The target's header is built once per encoder, and a stored memory tokenizes the document for each target once.

## Adding a source after training: Inkling 2 Mini

`thinkingmachines/Inkling-2-Mini` joins the released translator as an eighth **source**, without
retraining it: only its own encoder gains, input maps and per-stream states (86.9M parameters,
about 4% of the translator) were trained, against two frozen receivers (Ministral 3 8B, Qwen3
14B), with every shared block, receiver head and base model frozen.

- Inkling is a looped hybrid (layers 6-17 run three times: 48 layer visits from 24 modules,
  block attention residuals instead of one residual stream), so it is a source only.
  `looped.LoopedSource` reads its 49 streams (embedding + every visit) and prefills in chunks
  through its own cache. `models.CATALOG["inkling2-mini"]` loads it.
- `checkpoints.add_source` / `load_source_state` add a new source to any checkpoint;
  `checkpoints.resolve("inkling2-mini", "qwen3-14b")` and `checkpoints.load_resolved(...)`
  fetch both the base translator and the trained Inkling adapters (`d-s-b/speculative-encoding-inkling2-mini`,
  private during release prep; `source-inkling2-mini.pt` `v2-step250` + `target-inkling2-mini.pt`
  `recv-s2-step1000`, bf16).
- `training` holds the two stages (per-head K/V fit, then KL to the native cache).
- `scripts/train_inkling.py` (data, 2-GPU training on Modal), `scripts/eval_inkling.py`
  (paired evaluation through `SpeculativeEncoder`), `tests/test_looped.py`,
  `tests/test_training.py`.

Retention (receiver accuracy from Inkling's translated cache / from the document itself; strict
grading, paired, 245-question frozen suite covering HotpotQA, SQuAD, BoolQ, RACE, QuALITY, and
16k-token HotpotQA, `0` skipped):

| Receiver | trained against | H200 long-doc (step 625) | `longqa-v1` (step 100) | **`longqa-v2` (step 250)** | `v2` vs base (W/L, *p*) | `v2` `long32k` (`n=25`) |
|---|---|---:|---:|---:|---|---:|
| Ministral 3 8B | yes | 96.1% | 96.1% | **99.0%** | +2.9pp (8/2, 0.11) | **111.8%** (`19/17`) |
| Ministral 3 14B | yes | 92.8% | 92.8% | **96.6%** | +3.9pp (9/1, **0.022**) | **105.6%** (`19/18`) |
| Qwen3.5 9B | no (hybrid) | 95.0% | 96.8% | **96.4%** | +1.4pp (4/1, 0.38) | 81.0% (`17/21`) |
| Qwen3 14B | yes | 92.7% | 94.0% | **95.4%** | +2.8pp (6/0, **0.031**) | 84.2% (`16/19`) |
| Llama 3.1 8B | `v2` | 87.8% | 87.3% | **91.2%** | +3.4pp (7/0, **0.016**) | **93.8%** (`15/16`) |
| Gemma 4 12B | no (hybrid) | 87.3% | 88.7% | **90.1%** | +2.7pp (6/0, **0.031**) | **94.4%** (`17/18`) |
| Gemma 3 12B | no (hybrid) | 87.2% | 88.5% | **88.5%** | +1.4pp (4/1, 0.38) | **100.0%** (`17/17`) |
| **7-peer average** | | **91.3%** | **92.0%** | **93.9%** | **+2.6pp (44/5, `<1e-8`)** | **95.8%** *(95.2% pooled, `p=0.36`)* |

`scripts/longqa_inkling_v2.py` trains only Inkling's 86.9M sender weights for 250 steps (batch 4,
cosine `lr=5e-6`, up to 16k tokens on 1x B200) on offline failure-mined QuALITY + BoolQ + full
10-paragraph 8k–16k HotpotQA + short-QA anchor across all 4 full-attention peers, holding **RACE
100% out of distribution**. Every peer and every task improved over the H200 step-625 baseline
(44 wins / 5 losses, `p < 1e-8`): `long16k` jumped `90.5% -> 95.9%` pooled (`96.6%` macro, 4/0),
100% OOD `RACE` jumped `87.2% -> 89.7%` (9/1, `p = 0.022`), `SQuAD` reached `99.7%` (`304/305`),
`BoolQ` `95.3%` (8/0), `HotpotQA` `94.7%` (9/0), and `QuALITY` `86.5%`. Extrapolating 2x past
the 16k training cap to `long32k` (`n=25` per peer, `0` skipped) holds **95.2%** pooled
(`120/126`, **95.8%** macro, all 7 peers statistically indistinguishable from native, `p >= 0.22`).
The released 128x compressor works on Inkling's translated cache unchanged (QuALITY, ~5.6k tokens
kept as ~44: 87-91% of the full translated cache).

### The other direction: Inkling 2 Mini as a receiver

Inkling also **receives**. Its cache is not one K/V pair per layer: layers 6-17 run three times
per token and each run keeps its own cache layer (48 visits), with key and value inputs mixed
from finished blocks and gated by loop messages. `looped_target.LoopedTarget` predicts each
visit's key and value inputs (96 streams of width 2304 per token) and writes Inkling's cache with
its own frozen projections and short convolutions, in 2,048-token chunks, re-reading the last 4
document tokens natively. On Inkling's own inputs the written K/V match its native cache to
0.55% (max over visits), against a 10% bf16 floor between two native passes.

`checkpoints.add_target` adds an output head for Inkling (171.7M parameters); only it trains, from
two frozen senders (Qwen3 14B, Ministral 3 8B): `scripts/train_inkling.py::train --direction
receive` (3,000 cache-fit steps, then 1,000 distillation steps). Strict paired evaluation across
all 7 catalog senders (`scripts/eval_inkling.py::receiver` in HF for the first 4;
`scripts/eval_inkling_receiver_vllm.py` in vLLM via `VLLMLoopedCacheWriter` for the remaining 3,
exact same 245-question `RECEIVER_SUITE`, strictly injected `n=236` shown in parentheses):

| Sender | trained with | backend | retention | paired p |
|---|---|---|---|---|
| Qwen3 14B | yes | HF | **99%** | 0.69 |
| Ministral 3 8B | yes | HF | **98%** | 0.44 |
| Qwen3.5 9B | no | HF | **99%** | 0.83 |
| Ministral 3 14B | no | HF | **97%** | 0.26 |
| Llama 3.1 8B | no | vLLM | **96.3%** *(96.1% injected; 99.0% ≤8k)* | 0.10 |
| Gemma 4 12B | no | vLLM | **96.3%** *(96.1% injected; 97.9% ≤8k)* | 0.12 |
| Gemma 3 12B | no | vLLM | **94.4%** *(94.2% injected; 96.4% ≤8k)* | 0.017 |

All **14 / 14** Inkling directions (7 senders + 7 receivers) are now empirically measured; all 7
`Peer -> Inkling` directions land between **94.2% and 99%** (**97.0%** average, 6 of 7
statistically indistinguishable from native Inkling).

### Serving Inkling 2 Mini natively in vLLM (both directions)

Hugging Face dequantizes Inkling 2 Mini to 52.8 GiB of bf16 and runs eager attention (~18s at
32k tokens). Three vLLM-native serving modules bring Inkling to full bidirectional parity inside
vLLM with zero duplicate Hugging Face models on the GPU:

- **vLLM-native K/V-only receiver writer (`serving/vllm_writer.py`).** `VLLMCacheWriter`
  replaces HF `write_prefix` inside `CrossModelKVConnector`, reading the receiver's already-loaded
  vLLM weights (`input_layernorm`, K/V slice of `qkv_proj`, optional `k_norm`, `rotary_emb`) with
  `evict_after_load=True` and sub-block tail guards. `Qwen3 14B` fits on a single 80 GB H100
  (75.7 GB peak vs OOM before) and runs **1.91x faster** end-to-end at 32k on H100 (`4.15s` vs
  `7.94s` text, 4 docs x 4 Qs) and **2.87x faster** on RTX PRO 6000 with `longqa-v2 step250`
  (`5.09s` vs `14.59s` text, `9/9 = 100%` at 32k; `Ministral 3 8B` **2.19x faster** at 32k,
  `4.13s` vs `9.05s` text, `28/30 = 93.3%` overall across 8k/16k/32k).
- **Inkling as a vLLM sender (`serving/vllm_looped.py`).** `VLLMLoopedSource` wraps the official
  `vllm/vllm-openai:inkling-2-mini` engine (Blackwell: RTX PRO 6000 / B200; Hopper falls back to
  HF via `--sender-backend hf`) and hooks `Inkling2LoopModel._run_layer` to copy all 49 streams
  into pinned host RAM during native `FLASH_ATTN` + `INKLING_SCONV_SWA` + NVFP4/MXFP8 MoE prefill:
  **23.9 GB peak VRAM** (17.6 GiB weights) and **`0.38s` (8k) / `0.80s` (16k) / `1.72s` (32k)**
  steady-state (**10.5x faster** than HF, +130 ms capture overhead). Despite NVFP4/MXFP8 experts
  vs HF bf16 training, `longqa-v2 step250` achieves **45/46 (97.8%) QA hit agreement** (71.7%
  exact character match, 0 vLLM regressions: `vllm` 36/38 = 94.7% vs `hf` 35/38 = 92.1%; 6/6 on
  contract and 20/20 agreement on long QA) with HF bf16 on `Qwen3 14B` with 0 retraining. Wired
  into `scripts/swarm_xmodel.py` (`--sender-backend vllm`).
- **Inkling as a vLLM receiver (`serving/vllm_looped_target.py`).** `VLLMLoopedCacheWriter`
  projects Inkling's `UnifiedHead` one visit at a time (~150 MB transient VRAM at 32k) and
  launches Inkling's Triton `_attn_prologue_kernel` (`FUSE_QR=False`) to write all 48 paged KV
  caches and 48 `INKLING_SCONV_SWA` short-conv caches **in-place** into vLLM's prefix cache
  (64-token block aligned, leaving 4-67 real tail tokens so `ATTN`/`MLP` conv states refresh
  natively). On 1x RTX PRO 6000 (**24.7 GB peak**): **6/6 exact character match** on native
  self-check, **`0.079s` (8k, 4.52x) / `0.139s` (16k, 5.37x) / `0.262s` (32k, 6.09x)** vs native
  vLLM Inkling prefill (`1.595s` at 32k), and **21/26 vs 19/26 native (110.5% retention)** on
  `Qwen3 14B -> vLLM Inkling` (6 contract + 10 short + 10 long 6k-10k unseen QA, `recv-s2` head).

## Smaller GPUs

- The source model stays on the CPU except during its prefill.
- `enc.source_rows(text)` computes the source's hidden states once (`torch.save` them);
  `encode(..., source_rows=rows)` then needs no source model.
- `enc.encode_memory(text)` returns the translator's encoder output, which depends only on
  the source and is 5-7x smaller than the hidden states (`.save(path)` /
  `EncodedMemory.load(path)`). `encode(memory=mem)` on any encoder with that source skips
  the source prefill and the encoder; `SpeculativeEncoder(..., load_source=False)` never
  loads the source model.
- `chunk=16384` (translator tokens per call) fits Gemma pairs at 32k on an 80 GB GPU. An
  out-of-memory error during translation suggests a smaller chunk; output is identical.
- `MultiTargetEncoder(..., offload_targets=True)` keeps one target model on the GPU at a
  time.
- `device="cpu"` or `"mps"` runs the eager reference path (fast-inference level 0, no
  bf16 autocast); the fast path (levels 1-6, Triton kernels) needs CUDA.

## Layout

Read in this order:

| File | What |
|---|---|
| `examples/quickstart_cpu.py` | the whole flow on CPU with tiny random models |
| `examples/benchmark_ttft.py` | time to first token, native vs translated |
| `speculative_encoding/api.py` | `SpeculativeEncoder`, `MultiTargetEncoder`, `Encoded`, `answer_vllm` |
| `speculative_encoding/cli.py` | `split`, `encode`, `answer` |
| `speculative_encoding/encode.py` | the encode stage: translator direction, cache writers, KVzip selection, stored encoder output |
| `speculative_encoding/prompts.py` | token alignment, chat rendering and samples, grading |
| `speculative_encoding/models.py` | the model catalog, loading models, source hidden states |
| `speculative_encoding/checkpoints.py` | loading any checkpoint format, splitting, saving, downloading one pair |
| `speculative_encoding/handoff.py`, `prefix_ops.py` | encoding from token ids (relays); prefix algebra and key rotation |
| `speculative_encoding/settings.py` | library switches; CUDA vs CPU/MPS |
| `speculative_encoding/translator/` | `model` (the translator), `compressor`, `hf` (each model's HF interface), `fast_inference` and `kernels` (CUDA fast path) |
| `speculative_encoding/serving/` | `hf_engine` (answer with HF), `vllm_engine`, `vllm_connector`, `vllm_writer` (vLLM-native K/V writer), `vllm_looped` and `vllm_looped_target` (bidirectional vLLM Inkling), `transformers_compat` |

## Provenance

The serving path is the code behind the paper's long-document numbers, reshaped step by
step. Every step is checked against that reference: bit-exact on CPU (translator,
compressor, selection, prompts for 18 tokenizers, checkpoint loading) and end to end on
H100 for all seven models.
