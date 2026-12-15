"""Train Inkling 2 Mini's source weights against the frozen released translator, on Modal.

One container, two RTX PRO 6000s: Inkling 2 Mini (bf16, 53 GB) on GPU 0 produces each
document's 49 source streams; the receivers, the frozen translator and the trainable Inkling
weights (86.9M) sit on GPU 1. Only full-attention receivers train here (Ministral 3 8B,
Qwen3 14B; Llama 3.1 8B once the token has access).

    modal run scripts/train_inkling.py::prepare                     # data, once (CPU)
    modal run --detach scripts/train_inkling.py::smoke              # 30 + 20 steps, timings
    modal run --detach scripts/train_inkling.py::train --stage 1 --steps 17000 --name ink-s1 \
        --stop-at 3000                                              # pause to check the trend
    modal run --detach scripts/train_inkling.py::train --stage 2 --steps 8000 --name ink-s2 \\
        --init ink-s1

Runs live on the ``speculative-encoding-runs`` volume under ``/runs/<name>/``: ``log.jsonl``
(one line per step and per evaluation), ``latest.pt`` (source weights, optimizer, step:
a rerun with the same name resumes) and ``source-inkling2-mini-step<N>.pt`` snapshots.

Data (the paper's mix, reduced to what loads from the Hub without scripts): WikiText-103
articles packed to 0.25-8k tokens (stage 1, and continuation rows for stage 2), HotpotQA
distractor contexts, SQuAD, GSM8K and ARC-Challenge, each rendered as a document plus a
question and a reference answer.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import modal

app = modal.App("speculative-encoding-inkling-train")

GPU = "RTX-PRO-6000"
INKLING_DIR = "/weights/Inkling-2-Mini"
LOOPED = "inkling2-mini"
TARGETS = ("ministral3-8b", "qwen3-14b")
HERE = Path(__file__).resolve().parent.parent
DATA = "/runs/data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "datasets")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(HERE / "speculative_encoding", "/root/speculative_encoding")
    .add_local_file(HERE / "examples" / "sample_document.txt", "/root/sample_document.txt")
)
weights = modal.Volume.from_name("inkling-2-mini-weights")
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("speculative-encoding-runs", create_if_missing=True)
VOLUMES = {"/weights": weights, "/hf": hf_cache, "/runs": runs}
SECRETS = [modal.Secret.from_name("huggingface-secret")]

CONTINUE = "Continue the text exactly where the document stops."
GSM8K = "Solve the problem in the document. Reason step by step, then give the final answer."
ARC = "Which option answers the question in the document? Reply with the option's letter."
CONTRACT = [
    ("Who signed the agreement for the Contractor?", "Tomasz Wierzbicki"),
    ("On what date does the agreement end?", "31 March 2027"),
    ("What is the monthly base fee?", "18,400"),
    ("Within how many minutes must a technician arrive when a station stops pumping?", "90"),
    ("What is the minimum public liability insurance per claim?", "5,000,000"),
    ("Which station receives an additional visit in the middle of each month in summer?",
     "Pelham Heights"),
]


# ---- Data --------------------------------------------------------------------------------------

def _row(source, identifier, document, question, answer, kind):
    return {"source": source, "id": f"{source}:{identifier}", "document": document.strip(),
            "question": question, "answer": answer.strip(), "kind": kind}


def _wiki_articles(split):
    from datasets import load_dataset

    heading = re.compile(r"^ = [^=].* = $")
    article = []
    for line in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]:
        if heading.match(line.rstrip("\n")) and article:
            yield "".join(article)
            article = []
        article.append(line)
    if article:
        yield "".join(article)


def _wiki_rows(split, count, rng, *, min_tokens: int = 256, max_tokens: int = 8000):
    """Articles packed to a length drawn log-uniformly in [min_tokens, max_tokens] tokens (about
    four characters a token); the last ~1,000 characters become the continuation answer."""

    rows, articles = [], _wiki_articles(split)
    for index in range(count):
        budget = int(4 * min_tokens * (max_tokens / min_tokens) ** rng.random())
        text = ""
        while len(text) < budget + 1200:
            try:
                text += next(articles)
            except StopIteration:
                return rows
        text = text[:budget + 1200]
        cut = text.rfind(" ", 0, len(text) - 1000)
        rows.append(_row("wikitext", f"{split}-{index}", text[:cut], CONTINUE, text[cut:],
                         "continuation"))
    return rows


def _long_qa_rows(split, count, rng, *, source_name: str, min_tokens: int = 2500,
                  max_tokens: int = 10240):
    """Needle-in-haystack QA: 1-3 evidence sets from HotpotQA or SQuAD placed at random
    positions inside WikiText-103 filler of log-uniform [min_tokens, max_tokens] tokens.
    Strictly uses ``split`` for both filler and QA (no train/eval leakage)."""

    from datasets import load_dataset

    filler = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                                  split=split)["text"])
    if source_name == "long_hotpot":
        data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)

        def pick_item(idx):
            item = data[idx]
            text = "\n\n".join(f"{t}\n{''.join(s)}" for t, s in
                               zip(item["context"]["title"], item["context"]["sentences"]))
            return item["id"], text, item["question"], item["answer"]

        blocks_range = (1, 3)
    else:
        data = load_dataset("rajpurkar/squad", split=split)

        def pick_item(idx):
            item = data[idx]
            return item["id"], item["context"], item["question"], item["answers"]["text"][0]

        blocks_range = (1, 2)

    pool = list(range(len(data)))
    rng.shuffle(pool)
    cursor = 0

    def next_idx():
        nonlocal cursor
        if cursor >= len(pool):
            rng.shuffle(pool)
            cursor = 0
        val = pool[cursor]
        cursor += 1
        return val

    rows = []
    for i in range(count):
        target_tokens = int(min_tokens * (max_tokens / min_tokens) ** rng.random())
        n_blocks = rng.randint(*blocks_range)
        blocks = [pick_item(next_idx()) for _ in range(n_blocks)]
        chosen = rng.choice(blocks)
        budget = max(0, target_tokens * 4 - sum(len(b[1]) for b in blocks))
        start = rng.randrange(0, max(1, len(filler) - budget - 1))
        padding = filler[start:start + budget]
        cuts = sorted(rng.randrange(0, max(1, len(padding))) for _ in blocks)
        parts, last = [], 0
        for cut, (_, text, _, _) in zip(cuts, blocks):
            cut = padding.rfind("\n", 0, cut) + 1 if cut else 0
            parts += [padding[last:cut], "\n\n" + text + "\n\n"]
            last = cut
        parts.append(padding[last:])
        doc = "".join(parts)
        rows.append(_row(source_name, f"{split}-{i}-{chosen[0]}", doc, chosen[2], chosen[3],
                         "long_qa"))
    return rows


def _hotpot_rows(split, count, rng):
    from datasets import load_dataset

    data = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    picks = rng.sample(range(len(data)), min(count, len(data)))
    rows = []
    for index in picks:
        item = data[index]
        paragraphs = [f"{title}\n{''.join(sentences)}" for title, sentences in
                      zip(item["context"]["title"], item["context"]["sentences"])]
        rows.append(_row("hotpotqa", item["id"], "\n\n".join(paragraphs), item["question"],
                         item["answer"], "qa"))
    return rows


def _squad_rows(split, count, rng):
    from datasets import load_dataset

    data = load_dataset("rajpurkar/squad", split=split)
    picks = rng.sample(range(len(data)), min(count, len(data)))
    return [_row("squad", data[i]["id"], data[i]["context"], data[i]["question"],
                 data[i]["answers"]["text"][0], "qa") for i in picks]


def _gsm8k_rows(split, count, rng):
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", split=split)
    picks = rng.sample(range(len(data)), min(count, len(data)))
    return [_row("gsm8k", f"{split}-{i}", data[i]["question"], GSM8K, data[i]["answer"],
                 "reasoning") for i in picks]


def _arc_rows(split, count, rng):
    from datasets import load_dataset

    data = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    picks = rng.sample(range(len(data)), min(count, len(data)))
    rows = []
    for i in picks:
        item = data[i]
        options = "\n".join(f"{label}) {text}" for label, text in
                            zip(item["choices"]["label"], item["choices"]["text"]))
        rows.append(_row("arc", item["id"], f"{item['question']}\n\n{options}", ARC,
                         item["answerKey"], "mcq"))
    return rows


@app.function(image=image, volumes={"/runs": runs, "/hf": hf_cache}, timeout=2 * 60 * 60,
              cpu=8, memory=32768)
def prepare_data(train_rows: int = 30000, eval_rows: int = 60, seed: int = 0) -> str:
    rng = random.Random(seed)
    mix = {"wikitext": 0.35, "hotpotqa": 0.25, "squad": 0.15, "gsm8k": 0.15, "arc": 0.10}
    builders = {"wikitext": _wiki_rows, "hotpotqa": _hotpot_rows, "squad": _squad_rows,
                "gsm8k": _gsm8k_rows, "arc": _arc_rows}
    train_split = {"hotpotqa": "train", "squad": "train", "gsm8k": "train", "arc": "train",
                   "wikitext": "train"}
    eval_split = {"hotpotqa": "validation", "squad": "validation", "gsm8k": "test",
                  "arc": "test", "wikitext": "validation"}
    train, evaluation = [], []
    for name, share in mix.items():
        train += builders[name](train_split[name], int(train_rows * share), rng)
        evaluation += builders[name](eval_split[name], max(4, int(eval_rows * share)), rng)
    rng.shuffle(train)
    rng.shuffle(evaluation)
    Path(DATA).mkdir(parents=True, exist_ok=True)
    for file, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        with open(f"{DATA}/{file}", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    runs.commit()
    counts = {name: sum(row["source"] == name for row in train) for name in mix}
    report = {"train": len(train), "eval": len(evaluation), "train_by_source": counts}
    print(json.dumps(report), flush=True)
    return json.dumps(report)


@app.function(image=image, volumes={"/runs": runs, "/hf": hf_cache}, timeout=2 * 60 * 60,
              cpu=8, memory=32768)
def prepare_long_data(train_rows: int = 12000, seed: int = 1,
                      out_dir: str = "/runs/data-long") -> str:
    """Long-doc QA + short QA + continuation mix for Stage 2 distillation (keeps BoolQ, RACE,
    and QuALITY strictly out-of-distribution)."""

    rng = random.Random(seed)
    train = (
        _long_qa_rows("train", int(train_rows * 0.35), rng, source_name="long_hotpot",
                      min_tokens=2500, max_tokens=10240)
        + _long_qa_rows("train", int(train_rows * 0.15), rng, source_name="long_squad",
                        min_tokens=2500, max_tokens=10240)
        + _wiki_rows("train", int(train_rows * 0.15), rng, min_tokens=1000, max_tokens=10240)
        + _hotpot_rows("train", int(train_rows * 0.15), rng)
        + _squad_rows("train", int(train_rows * 0.10), rng)
        + _arc_rows("train", int(train_rows * 0.05), rng)
        + _gsm8k_rows("train", int(train_rows * 0.05), rng)
    )
    evaluation = (
        _long_qa_rows("validation", 15, rng, source_name="long_hotpot",
                      min_tokens=6000, max_tokens=10240)
        + _long_qa_rows("validation", 15, rng, source_name="long_squad",
                        min_tokens=6000, max_tokens=10240)
        + _hotpot_rows("validation", 10, rng)
        + _squad_rows("validation", 10, rng)
        + _wiki_rows("validation", 10, rng, min_tokens=2000, max_tokens=10240)
    )
    rng.shuffle(train)
    rng.shuffle(evaluation)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for file, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        with open(f"{out_dir}/{file}", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    runs.commit()
    sources = sorted({r["source"] for r in train})
    report = {
        "out_dir": out_dir, "train": len(train), "eval": len(evaluation),
        "train_by_source": {s: sum(r["source"] == s for r in train) for s in sources},
        "eval_by_source": {s: sum(r["source"] == s for r in evaluation)
                           for s in sorted({r["source"] for r in evaluation})},
        "avg_chars_long_qa": round(
            sum(len(r["document"]) for r in train if r["kind"] == "long_qa")
            / max(1, sum(r["kind"] == "long_qa" for r in train))),
    }
    print(json.dumps(report), flush=True)
    return json.dumps(report)


# ---- Training ----------------------------------------------------------------------------------

def _load_rows(file, data_dir: str = DATA):
    with open(f"{data_dir}/{file}") as handle:
        return [json.loads(line) for line in handle]


class Trainer:
    """Everything one training container holds: Inkling on GPU 0; receivers, translator and
    optimizer on GPU 1."""

    def __init__(self, targets, *, stage, lr, warmup, steps, schedule, weight_decay, clip,
                 init_state=None, max_doc_tokens: int = 8192):
        import torch
        from transformers import AutoTokenizer

        from speculative_encoding import checkpoints, looped, training
        from speculative_encoding import models as se_models
        from speculative_encoding import prompts as se_prompts
        from speculative_encoding.translator import fast_inference

        self.torch, self.training, self.checkpoints = torch, training, checkpoints
        self.se_prompts = se_prompts
        self.stage, self.targets = int(stage), list(targets)
        self.source_device, self.device = torch.device("cuda:0"), torch.device("cuda:1")
        torch.cuda.set_device(self.device)
        fast_inference.install(0)  # eager blocks: the fast executor is no-grad only
        self.source = looped.load_looped(INKLING_DIR, None, device=self.source_device,
                                         name=LOOPED)
        self.source_tokenizer = looped.patch_chat_template(
            AutoTokenizer.from_pretrained(INKLING_DIR))
        self.receivers = {}
        for key in self.targets:
            interface, tokenizer = se_models.load_model(key, device=self.device)
            if not interface.all_full_attention:
                raise NotImplementedError(f"{key}: only full-attention receivers train here")
            self.receivers[key] = (interface, tokenizer)
        folders = {checkpoints.resolve("qwen3-14b", key).checkpoint for key in self.targets}
        assert len(folders) == 1, folders
        folder = folders.pop()
        translator = checkpoints.load_checkpoint(folder, sources=[], targets=self.targets)
        checkpoints.add_source(translator, LOOPED, self.source.source_geometry(),
                               state_init="depth_mean",
                               references=checkpoints.checkpoint_states(folder),
                               generator=torch.Generator().manual_seed(0))
        if init_state is not None:
            checkpoints.load_source_state(translator, LOOPED, init_state)
        self.translator = translator.to(self.device).eval()
        self.trainable = training.freeze_all_but_source(self.translator, LOOPED)
        training.checkpoint_blocks(self.translator)
        self.optimizer = torch.optim.AdamW(self.trainable, lr=lr, weight_decay=weight_decay)
        self.schedule = dict(base=lr, warmup=warmup, steps=steps, schedule=schedule)
        self.clip, self.step = clip, 0
        self.config = {**se_prompts.SERVING_CONFIG, "max_doc_tokens": int(max_doc_tokens),
                       "name": se_prompts.SERVING_ARM}

    # -- one document ---------------------------------------------------------------------
    def samples(self, row):
        """``{target: Sample}`` for ``row`` (None when a target renders it empty) and the
        source rows on GPU 1, computed once for every target."""

        torch, se_prompts = self.torch, self.se_prompts
        chat = se_prompts.chat_row(row["source"], row["id"], row["document"],
                                   question=row["question"], target=row["answer"])
        samples = {}
        for key, (_, tokenizer) in self.receivers.items():
            sample = se_prompts.make_sample(chat, self.source_tokenizer, tokenizer, kind="task",
                                            target_text=row["answer"], config=self.config)
            if sample is not None:
                samples[key] = sample
        if not samples:
            return None, None
        first = next(iter(samples.values()))
        host = self.source.source_rows_host(first.source.header_ids, first.source.doc_ids,
                                            self.device)
        rows = host[0:len(host)]
        assert all(s.source.doc_ids == first.source.doc_ids for s in samples.values())
        return samples, rows

    def losses(self, row, *, grad):
        """Per-target loss (and per-target gradients when ``grad``) for one row."""

        torch, training = self.torch, self.training
        samples, rows = self.samples(row)
        if samples is None:
            return {}, {}
        losses, gradients = {}, {}
        for key, sample in samples.items():
            interface = self.receivers[key][0]
            prepared = training.prepare(interface, sample, rows, self.device, stage=self.stage)
            with torch.set_grad_enabled(grad):
                hidden = training.translate(self.translator, LOOPED, prepared, interface)
                loss = training.loss_for(self.stage, interface, prepared, hidden)
                if grad:
                    gradients[key] = torch.autograd.grad(loss, self.trainable)
            losses[key] = float(loss.detach())
            del prepared, hidden, loss
        return losses, gradients

    def train_step(self, row):
        torch, training = self.torch, self.training
        started = time.perf_counter()
        losses, gradients = self.losses(row, grad=True)
        if not gradients:
            return None
        grads = list(gradients.values())
        combined = (training.balanced_gradient(grads) if len(grads) > 1
                    else [g.float() for g in grads[0]])
        norm = float(torch.sqrt(sum(g.square().sum() for g in combined)))
        scale = min(1.0, self.clip / max(norm, 1e-12))
        for parameter, gradient in zip(self.trainable, combined):
            parameter.grad = (gradient * scale).to(parameter.dtype)
        lr = training.learning_rate(self.step, **self.schedule)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        return {"step": self.step, "stage": self.stage, "row": row["id"], "loss": losses,
                "grad_norm": round(norm, 4), "lr": lr,
                "seconds": round(time.perf_counter() - started, 2),
                "gpu1_peak_gb": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 1)}

    # -- evaluation -----------------------------------------------------------------------
    def evaluate(self, rows, *, qa_rows=24, max_new_tokens=48):
        """Mean stage loss on ``rows``, and answers to short-answer questions (HotpotQA,
        SQuAD and the sample contract) from the translated cache vs the native document."""

        torch, training, se_prompts = self.torch, self.training, self.se_prompts
        from speculative_encoding.models import generation_config

        started = time.perf_counter()
        totals = {}
        with torch.no_grad():
            for row in rows:
                for key, value in self.losses(row, grad=False)[0].items():
                    totals.setdefault(key, []).append(value)
        report = {"step": self.step, "stage": self.stage, "eval": True,
                  "loss": {k: round(sum(v) / len(v), 5) for k, v in totals.items()}}
        contract = Path("/root/sample_document.txt").read_text()
        short_questions = [r for r in rows if r["kind"] == "qa"][:qa_rows] + [
            {"source": "contract", "id": f"contract:{i}", "document": contract,
             "question": q, "answer": a, "kind": "qa"} for i, (q, a) in enumerate(CONTRACT)]
        long_questions = [r for r in rows if r["kind"] == "long_qa"][:qa_rows]

        def run_qa(qlist):
            qa = {}
            for row in qlist:
                samples, source_rows = self.samples(row)
                for key, sample in (samples or {}).items():
                    interface, tokenizer = self.receivers[key]
                    eos = generation_config(interface.model, 1)["eos_token_ids"]
                    prepared = training.prepare(interface, sample, source_rows, self.device,
                                                stage=1)
                    with torch.no_grad():
                        hidden = training.translate(self.translator, LOOPED, prepared, interface)
                        cache, _ = interface.write_prefix(prepared.doc_ids, hidden,
                                                          prepared.header_cache,
                                                          prepared.doc.target_positions)
                        after = torch.tensor(sample.target.after_ids, device=self.device)
                        start = len(prepared.header_ids) + int(prepared.doc_ids.numel())
                        translated = interface.greedy(cache, after, start,
                                                      max_new_tokens=max_new_tokens,
                                                      eos_token_ids=eos)
                        native_ids = torch.tensor(sample.target.header_ids + sample.target.doc_ids
                                                  + sample.target.after_ids, device=self.device)
                        native = interface.generate(native_ids, max_new_tokens=max_new_tokens,
                                                    eos_token_ids=eos)
                    del prepared, hidden, cache
                    for arm, ids in (("translated", translated), ("native", native)):
                        text = tokenizer.decode(ids, skip_special_tokens=True)
                        entry = qa.setdefault(key, {}).setdefault(arm, {"f1": [], "hit": []})
                        entry["f1"].append(se_prompts.token_f1(text, row["answer"]))
                        entry["hit"].append(se_prompts.normalize_text(row["answer"])
                                            in se_prompts.normalize_text(text))
            return {key: {arm: {"f1": round(sum(v["f1"]) / len(v["f1"]), 4),
                                "hit": round(sum(v["hit"]) / len(v["hit"]), 4),
                                "n": len(v["f1"])} for arm, v in arms.items()}
                    for key, arms in qa.items()}

        report["qa"] = run_qa(short_questions)
        if long_questions:
            report["qa_long"] = run_qa(long_questions)
        report["seconds"] = round(time.perf_counter() - started, 1)
        return report

    # -- state ----------------------------------------------------------------------------
    def save(self, folder, *, snapshot=False):
        torch = self.torch
        state = {name: value.detach().cpu() for name, value in
                 self.checkpoints.source_state(self.translator, LOOPED).items()}
        torch.save({"source": state, "optimizer": self.optimizer.state_dict(),
                    "step": self.step, "stage": self.stage}, f"{folder}/latest.pt")
        if snapshot:
            torch.save(state, f"{folder}/source-{LOOPED}-step{self.step}.pt")
        runs.commit()

    def resume(self, folder):
        path = Path(folder) / "latest.pt"
        if not path.exists():
            return False
        saved = self.torch.load(path, map_location="cpu")
        if saved["stage"] != self.stage:
            raise ValueError(f"{folder} holds stage {saved['stage']}, not {self.stage}")
        self.checkpoints.load_source_state(self.translator, LOOPED, saved["source"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.step = int(saved["step"])
        return True


SENDERS = ("qwen3-14b", "ministral3-8b")


class ReceiverTrainer(Trainer):
    """The other direction: Inkling 2 Mini *receives*. The senders (frozen, with their
    released encoder weights) sit on GPU 0; Inkling as a target (``LoopedTarget``), the
    translator and the trainable Inkling head on GPU 1. Per-sender gradients are balanced as
    per-target ones are in ``Trainer``."""

    def __init__(self, senders, *, stage, lr, warmup, steps, schedule, weight_decay, clip,
                 init_state=None, max_doc_tokens: int = 8192):
        import torch
        from transformers import AutoTokenizer

        from speculative_encoding import checkpoints, looped, training
        from speculative_encoding import models as se_models
        from speculative_encoding import prompts as se_prompts
        from speculative_encoding.looped_target import LoopedTarget
        from speculative_encoding.translator import fast_inference

        self.torch, self.training, self.checkpoints = torch, training, checkpoints
        self.se_prompts, self.se_models = se_prompts, se_models
        self.stage, self.targets = int(stage), list(senders)  # ``targets``: logged keys
        self.source_device, self.device = torch.device("cuda:0"), torch.device("cuda:1")
        torch.cuda.set_device(self.device)
        fast_inference.install(0)
        self.senders = {key: se_models.load_model(key, device=self.source_device)
                        for key in self.targets}
        source = looped.load_looped(INKLING_DIR, None, device=self.device, name=LOOPED,
                                    check=False)
        self.receiver = LoopedTarget(source.model, LOOPED, check=False, tail=4)
        self.receiver_tokenizer = looped.patch_chat_template(
            AutoTokenizer.from_pretrained(INKLING_DIR))
        folder = checkpoints.resolve(self.targets[0], self.targets[-1]).checkpoint
        translator = checkpoints.load_checkpoint(folder, sources=self.targets, targets=[])
        references = checkpoints.checkpoint_head_states(folder)
        checkpoints.add_target(translator, LOOPED, self.receiver.target_geometry(),
                               state_init="mean", references=references)
        if init_state is not None:
            checkpoints.load_target_state(translator, LOOPED, init_state)
        self.translator = translator.to(self.device).eval()
        self.trainable = training.freeze_all_but_target(self.translator, LOOPED)
        training.checkpoint_blocks(self.translator)
        self.optimizer = torch.optim.AdamW(self.trainable, lr=lr, weight_decay=weight_decay)
        self.schedule = dict(base=lr, warmup=warmup, steps=steps, schedule=schedule)
        self.clip, self.step = clip, 0
        self.config = {**se_prompts.SERVING_CONFIG, "max_doc_tokens": int(max_doc_tokens),
                       "name": se_prompts.SERVING_ARM}
        self.eos = se_models.generation_config(self.receiver.model, 1)["eos_token_ids"]

    def _sender_sample(self, key, row):
        interface, tokenizer = self.senders[key]
        chat = self.se_prompts.chat_row(row["source"], row["id"], row["document"],
                                        question=row["question"], target=row["answer"])
        sample = self.se_prompts.make_sample(chat, tokenizer, self.receiver_tokenizer,
                                             kind="task", target_text=row["answer"],
                                             config=self.config)
        if sample is None:
            return None, None
        host = self.se_models.source_rows_host(interface, sample.source.header_ids,
                                               sample.source.doc_ids, self.device)
        return sample, host[0:len(host)]

    def losses(self, row, *, grad):
        torch, training = self.torch, self.training
        losses, gradients = {}, {}
        for key in self.targets:
            sample, rows = self._sender_sample(key, row)
            if sample is None:
                continue
            prepared = training.prepare(self.receiver, sample, rows, self.device,
                                        stage=self.stage)
            with torch.set_grad_enabled(grad):
                hidden = training.translate(self.translator, key, prepared, self.receiver)
                loss = training.loss_for(self.stage, self.receiver, prepared, hidden)
                if grad:
                    gradients[key] = torch.autograd.grad(loss, self.trainable)
            losses[key] = float(loss.detach())
            del prepared, hidden, loss, rows
        return losses, gradients

    def evaluate(self, rows, *, qa_rows=24, max_new_tokens=48):
        """Held-out stage loss, and Inkling's answers from each sender's translated cache vs
        from the document itself."""

        torch, se_prompts = self.torch, self.se_prompts
        started = time.perf_counter()
        totals = {}
        with torch.no_grad():
            for row in rows:
                for key, value in self.losses(row, grad=False)[0].items():
                    totals.setdefault(key, []).append(value)
        report = {"step": self.step, "stage": self.stage, "eval": True,
                  "loss": {k: round(sum(v) / len(v), 5) for k, v in totals.items()}}
        contract = Path("/root/sample_document.txt").read_text()
        questions = [r for r in rows if r["kind"] == "qa"][:qa_rows] + [
            {"source": "contract", "id": f"contract:{i}", "document": contract,
             "question": q, "answer": a, "kind": "qa"} for i, (q, a) in enumerate(CONTRACT)]
        qa, target = {}, self.receiver
        for row in questions:
            native_text = None
            for key in self.targets:
                sample, source_rows = self._sender_sample(key, row)
                if sample is None:
                    continue
                with torch.no_grad():
                    prepared = self.training.prepare(target, sample, source_rows, self.device,
                                                     stage=2)
                    hidden = self.training.translate(self.translator, key, prepared, target)
                    cache, _ = target.write_prefix(prepared.doc_ids, hidden,
                                                   prepared.header_cache,
                                                   prepared.doc.target_positions)
                    after = torch.tensor(sample.target.after_ids, device=self.device)
                    start = len(prepared.header_ids) + int(prepared.doc_ids.numel())
                    translated = target.greedy(cache, after, start,
                                               max_new_tokens=max_new_tokens,
                                               eos_token_ids=self.eos)
                    if native_text is None:  # Inkling reading the document: one per question
                        native_cache = target.native_prefix(torch.tensor(
                            sample.target.header_ids + sample.target.doc_ids,
                            device=self.device))
                        native_text = self.receiver_tokenizer.decode(
                            target.greedy(native_cache, after, start,
                                          max_new_tokens=max_new_tokens,
                                          eos_token_ids=self.eos), skip_special_tokens=True)
                        del native_cache
                    del prepared, hidden, cache
                texts = (("translated", self.receiver_tokenizer.decode(
                    translated, skip_special_tokens=True)), ("native", native_text))
                for arm, text in texts:
                    entry = qa.setdefault(key, {}).setdefault(arm, {"f1": [], "hit": []})
                    entry["f1"].append(se_prompts.token_f1(text, row["answer"]))
                    entry["hit"].append(se_prompts.normalize_text(row["answer"])
                                        in se_prompts.normalize_text(text))
        report["qa"] = {key: {arm: {"f1": round(sum(v["f1"]) / len(v["f1"]), 4),
                                    "hit": round(sum(v["hit"]) / len(v["hit"]), 4),
                                    "n": len(v["f1"])} for arm, v in arms.items()}
                        for key, arms in qa.items()}
        report["seconds"] = round(time.perf_counter() - started, 1)
        return report

    def save(self, folder, *, snapshot=False):
        state = {name: value.detach().cpu() for name, value in
                 self.checkpoints.target_state(self.translator, LOOPED).items()}
        self.torch.save({"target": state, "optimizer": self.optimizer.state_dict(),
                         "step": self.step, "stage": self.stage}, f"{folder}/latest.pt")
        if snapshot:
            self.torch.save(state, f"{folder}/target-{LOOPED}-step{self.step}.pt")
        runs.commit()

    def resume(self, folder):
        path = Path(folder) / "latest.pt"
        if not path.exists():
            return False
        saved = self.torch.load(path, map_location="cpu")
        if saved["stage"] != self.stage:
            raise ValueError(f"{folder} holds stage {saved['stage']}, not {self.stage}")
        self.checkpoints.load_target_state(self.translator, LOOPED, saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.step = int(saved["step"])
        return True


class SingleGPUTrainer:
    """Phase-batched single-GPU sender trainer (fits Inkling 2 Mini + 3 receivers + 10k-token
    docs on ONE 80 GB H100).

    Because Inkling and all receivers are frozen, we alternate cleanly on ``cuda:0``:
    1. Move Inkling onto GPU, extract ``source_rows`` for ``source_chunk`` docs into host RAM,
       then park Inkling on CPU.
    2. For each mini-batch of ``batch_size`` docs, swap each receiver onto GPU one at a time,
       accumulate its gradients over the mini-batch, then combine across receivers with
       GradNorm ``balanced_gradient`` and take one AdamW step.
    """

    def __init__(self, targets, *, stage, lr, warmup, steps, schedule, weight_decay, clip,
                 init_state=None, max_doc_tokens: int = 12288, batch_size: int = 4,
                 source_chunk: int = 32):
        import torch
        from accelerate.hooks import remove_hook_from_module
        from transformers import AutoTokenizer

        from speculative_encoding import checkpoints, looped, training
        from speculative_encoding import models as se_models
        from speculative_encoding import prompts as se_prompts
        from speculative_encoding.translator import fast_inference

        self.torch, self.training, self.checkpoints = torch, training, checkpoints
        self.se_prompts, self.se_models = se_prompts, se_models
        self.stage, self.targets = int(stage), list(targets)
        self.device = torch.device("cuda:0")
        self.batch_size = int(batch_size)
        self.source_chunk = int(source_chunk)
        torch.cuda.set_device(self.device)
        fast_inference.install(0)

        # Load Inkling on GPU (for bf16 dequant), strip accelerate hooks so .to("cpu") works,
        # then park it in host RAM.
        self.source = looped.load_looped(INKLING_DIR, None, device=self.device, name=LOOPED)
        remove_hook_from_module(self.source.model, recurse=True)
        self.source.model.to("cpu")
        torch.cuda.empty_cache()
        self.source_tokenizer = looped.patch_chat_template(
            AutoTokenizer.from_pretrained(INKLING_DIR))

        # Load each receiver on CPU (or verify briefly on GPU if desired); only one moves to GPU
        # at a time during training/eval.
        self.receivers = {}
        for key in self.targets:
            interface, tokenizer = se_models.load_model(key, device="cpu", check=False)
            if not interface.all_full_attention:
                raise NotImplementedError(f"{key}: only full-attention receivers train here")
            self.receivers[key] = (interface, tokenizer)

        folders = {checkpoints.resolve("qwen3-14b", key).checkpoint for key in self.targets}
        assert len(folders) == 1, folders
        folder = folders.pop()
        translator = checkpoints.load_checkpoint(folder, sources=[], targets=self.targets)
        checkpoints.add_source(translator, LOOPED, self.source.source_geometry(),
                               state_init="depth_mean",
                               references=checkpoints.checkpoint_states(folder),
                               generator=torch.Generator().manual_seed(0))
        if init_state is not None:
            checkpoints.load_source_state(translator, LOOPED, init_state)
        self.translator = translator.to(self.device).eval()
        self.trainable = training.freeze_all_but_source(self.translator, LOOPED)
        training.checkpoint_blocks(self.translator)
        self.optimizer = torch.optim.AdamW(self.trainable, lr=lr, weight_decay=weight_decay)
        self.schedule = dict(base=lr, warmup=warmup, steps=steps, schedule=schedule)
        self.clip, self.step, self.docs_seen = clip, 0, 0
        self.config = {**se_prompts.SERVING_CONFIG, "max_doc_tokens": int(max_doc_tokens),
                       "name": se_prompts.SERVING_ARM}
        total_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
        # On 141 GB H200 / 192 GB B200, all 3 receivers (~73.5 GB) + translator (~3.5 GB) fit
        # simultaneously with ~64 GB free for activations -> swap once per source_chunk, not step!
        self.resident_receivers = total_gb >= 120.0
        self._receivers_on_gpu = False

    def load_receivers_to_gpu(self):
        if self._receivers_on_gpu:
            return
        for key in self.targets:
            self.receivers[key][0].model.to(self.device)
        self._receivers_on_gpu = True

    def offload_receivers_to_cpu(self):
        if not self._receivers_on_gpu:
            return
        for key in self.targets:
            self.receivers[key][0].model.to("cpu")
        self._receivers_on_gpu = False
        self.torch.cuda.empty_cache()

    def _build_samples(self, row):
        se_prompts = self.se_prompts
        chat = se_prompts.chat_row(row["source"], row["id"], row["document"],
                                   question=row["question"], target=row["answer"])
        samples = {}
        for key, (_, tokenizer) in self.receivers.items():
            sample = se_prompts.make_sample(chat, self.source_tokenizer, tokenizer, kind="task",
                                            target_text=row["answer"], config=self.config)
            if sample is not None:
                samples[key] = sample
        return samples or None

    def extract_source_rows(self, rows):
        """Move Inkling onto GPU once, capture ``source_rows`` for every row into CPU RAM,
        then move Inkling back to CPU."""

        torch = self.torch
        self.offload_receivers_to_cpu()
        items = []
        self.source.model.to(self.device)
        try:
            for row in rows:
                samples = self._build_samples(row)
                if not samples:
                    continue
                first = next(iter(samples.values()))
                host = self.source.source_rows_host(
                    first.source.header_ids, first.source.doc_ids, self.device)
                # Copy stream-major pinned slice directly to a plain CPU tensor (no GPU copy).
                rows_cpu = host.host[:, host.start:].transpose(0, 1).contiguous().clone()
                items.append((row, samples, rows_cpu))
        finally:
            self.source.model.to("cpu")
            torch.cuda.empty_cache()
        return items

    def _document_loss(self, row, key, sample, rows_gpu):
        interface, _ = self.receivers[key]
        prepared = self.training.prepare(interface, sample, rows_gpu, self.device, stage=self.stage)
        hidden = self.training.translate(self.translator, LOOPED, prepared, interface)
        return self.training.loss_for(self.stage, interface, prepared, hidden)

    def train_batch(self, batch_items):
        """One GradNorm-balanced optimizer step over ``batch_items`` (each ``(row, samples,
        rows_cpu)``). Keeps all receivers resident on H200/B200; swaps per receiver on 80 GB GPUs."""

        torch, training = self.torch, self.training
        started = time.perf_counter()
        if self.resident_receivers:
            self.load_receivers_to_gpu()
        per_target_grads = {}
        per_target_losses = {}
        skipped = []
        for key in self.targets:
            interface, _ = self.receivers[key]
            swap = not self.resident_receivers
            if swap:
                interface.model.to(self.device)
            accum = None
            losses = []
            try:
                for row, samples, rows_cpu in batch_items:
                    sample = samples.get(key)
                    if sample is None:
                        continue
                    try:
                        rows_gpu = rows_cpu.to(self.device, non_blocking=True)
                        loss = self._document_loss(row, key, sample, rows_gpu)
                        grads = torch.autograd.grad(loss, self.trainable)
                        losses.append(float(loss.detach()))
                        if accum is None:
                            accum = [g.float() for g in grads]
                        else:
                            for a, g in zip(accum, grads):
                                a.add_(g.float())
                        del rows_gpu, loss, grads
                    except torch.OutOfMemoryError as error:
                        torch.cuda.empty_cache()
                        skipped.append(f"{key}:{row['id']}:{str(error)[:80]}")
            finally:
                if swap:
                    interface.model.to("cpu")
                    torch.cuda.empty_cache()
            if accum is not None and losses:
                inv = 1.0 / len(losses)
                per_target_grads[key] = [g * inv for g in accum]
                per_target_losses[key] = round(sum(losses) / len(losses), 5)

        if not per_target_grads:
            return None
        grads_list = list(per_target_grads.values())
        combined = (training.balanced_gradient(grads_list) if len(grads_list) > 1
                    else grads_list[0])
        norm = float(torch.sqrt(sum(g.square().sum() for g in combined)))
        scale = min(1.0, self.clip / max(norm, 1e-12))
        for parameter, gradient in zip(self.trainable, combined):
            parameter.grad = (gradient * scale).to(parameter.dtype)
        lr = training.learning_rate(self.step, **self.schedule)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        self.docs_seen += len(batch_items)
        record = {
            "step": self.step, "docs": self.docs_seen, "stage": self.stage,
            "batch": len(batch_items), "loss": per_target_losses,
            "grad_norm": round(norm, 4), "lr": lr,
            "seconds": round(time.perf_counter() - started, 2),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 1),
        }
        if skipped:
            record["skipped"] = skipped
        return record

    def evaluate(self, rows, *, qa_rows=20, max_new_tokens=48, record_pairs=False):
        """Phase-batched evaluation on 1 GPU: Inkling runs once over all eval + contract rows,
        then each receiver evaluates KL + short QA + long QA one at a time."""

        torch, training, se_prompts = self.torch, self.training, self.se_prompts
        from speculative_encoding.models import generation_config

        started = time.perf_counter()
        contract = Path("/root/sample_document.txt").read_text()
        contract_rows = [
            {"source": "contract", "id": f"contract:{i}", "document": contract,
             "question": q, "answer": a, "kind": "qa"} for i, (q, a) in enumerate(CONTRACT)]
        short_ids = {r["id"] for r in [r for r in rows if r["kind"] == "qa"][:qa_rows]} | {
            r["id"] for r in contract_rows}
        long_ids = {r["id"] for r in [r for r in rows if r["kind"] == "long_qa"][:qa_rows]}
        eval_ids = {r["id"] for r in rows}

        extracted = self.extract_source_rows(list(rows) + contract_rows)
        totals, qa_short, qa_long, pairs = {}, {}, {}, []
        if self.resident_receivers:
            self.load_receivers_to_gpu()

        for key in self.targets:
            interface, tokenizer = self.receivers[key]
            swap = not self.resident_receivers
            if swap:
                interface.model.to(self.device)
            eos = generation_config(interface.model, 1)["eos_token_ids"]
            try:
                for row, samples, rows_cpu in extracted:
                    sample = samples.get(key)
                    if sample is None:
                        continue
                    rid = row["id"]
                    with torch.no_grad():
                        rows_gpu = rows_cpu.to(self.device, non_blocking=True)
                        if rid in eval_ids:
                            prepared = training.prepare(
                                interface, sample, rows_gpu, self.device, stage=self.stage)
                            hidden = training.translate(
                                self.translator, LOOPED, prepared, interface)
                            loss = training.loss_for(self.stage, interface, prepared, hidden)
                            totals.setdefault(key, []).append(float(loss.detach()))
                            del prepared, hidden, loss
                        if rid in short_ids or rid in long_ids:
                            prepared = training.prepare(
                                interface, sample, rows_gpu, self.device, stage=1)
                            hidden = training.translate(
                                self.translator, LOOPED, prepared, interface)
                            cache, _ = interface.write_prefix(
                                prepared.doc_ids, hidden, prepared.header_cache,
                                prepared.doc.target_positions)
                            after = torch.tensor(sample.target.after_ids, device=self.device)
                            start = len(prepared.header_ids) + int(prepared.doc_ids.numel())
                            translated = interface.greedy(
                                cache, after, start, max_new_tokens=max_new_tokens,
                                eos_token_ids=eos)
                            native_ids = torch.tensor(
                                sample.target.header_ids + sample.target.doc_ids
                                + sample.target.after_ids, device=self.device)
                            native = interface.generate(
                                native_ids, max_new_tokens=max_new_tokens, eos_token_ids=eos)
                            del prepared, hidden, cache
                            bucket = qa_long if rid in long_ids else qa_short
                            for arm, ids in (("translated", translated), ("native", native)):
                                text = tokenizer.decode(ids, skip_special_tokens=True)
                                entry = bucket.setdefault(key, {}).setdefault(
                                    arm, {"f1": [], "hit": []})
                                entry["f1"].append(se_prompts.token_f1(text, row["answer"]))
                                entry["hit"].append(
                                    se_prompts.normalize_text(row["answer"])
                                    in se_prompts.normalize_text(text))
                            if record_pairs:
                                pairs.append({"receiver": key, "id": rid, "long": rid in long_ids,
                                              **{arm: bucket[key][arm]["hit"][-1]
                                                 for arm in ("native", "translated")}})
                        del rows_gpu
            finally:
                if swap:
                    interface.model.to("cpu")
                    torch.cuda.empty_cache()

        def summarize_qa(bucket):
            return {key: {arm: {"f1": round(sum(v["f1"]) / len(v["f1"]), 4),
                                "hit": round(sum(v["hit"]) / len(v["hit"]), 4),
                                "n": len(v["f1"])} for arm, v in arms.items()}
                    for key, arms in bucket.items()}

        report = {
            "step": self.step, "docs": self.docs_seen, "stage": self.stage, "eval": True,
            "loss": {k: round(sum(v) / len(v), 5) for k, v in totals.items()},
            "qa": summarize_qa(qa_short),
            "seconds": round(time.perf_counter() - started, 1),
        }
        if qa_long:
            report["qa_long"] = summarize_qa(qa_long)
        if record_pairs:
            report["pairs"] = pairs
        return report

    def save(self, folder, *, snapshot=False):
        torch = self.torch
        state = {name: value.detach().cpu() for name, value in
                 self.checkpoints.source_state(self.translator, LOOPED).items()}
        torch.save({"source": state, "optimizer": self.optimizer.state_dict(),
                    "step": self.step, "docs": self.docs_seen, "stage": self.stage},
                   f"{folder}/latest.pt")
        if snapshot:
            torch.save(state, f"{folder}/source-{LOOPED}-step{self.step}.pt")
        runs.commit()

    def resume(self, folder):
        path = Path(folder) / "latest.pt"
        if not path.exists():
            return False
        saved = self.torch.load(path, map_location="cpu")
        if saved["stage"] != self.stage:
            raise ValueError(f"{folder} holds stage {saved['stage']}, not {self.stage}")
        self.checkpoints.load_source_state(self.translator, LOOPED, saved["source"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.step = int(saved["step"])
        self.docs_seen = int(saved.get("docs", self.step * self.batch_size))
        return True


def _log(handle, record):
    line = json.dumps(record)
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


@app.function(image=image, gpu=f"{GPU}:2", volumes=VOLUMES, secrets=SECRETS,
              timeout=24 * 60 * 60, memory=196608)
def train_run(name: str, stage: int = 1, steps: int = 17000, targets: str = ",".join(TARGETS),
              lr: float | None = None, warmup: int | None = None, schedule: str | None = None,
              weight_decay: float = 1e-3, clip: float = 1.0, eval_every: int = 1000,
              save_every: int = 500, snapshot_every: int = 2000, init: str = "",
              init_file: str = "", eval_rows: int = 60, seed: int = 0, stop_at: int = 0,
              direction: str = "send", data_dir: str = DATA,
              max_doc_tokens: int = 8192) -> str:
    """Stage 1 defaults: lr 3e-4, 300 warmup steps, cosine; stage 2: lr 1e-5, 50 warmup
    steps, constant (the released checkpoint's recipe). ``init``: a run name whose latest
    source weights start this run (stage 2 from stage 1); ``init_file``: explicit path under
    ``/runs/`` (e.g. ``ink-s2/state-step1500.pt``). ``stop_at``: pause at this step
    (saved; the schedule still spans ``steps``, so rerunning the same name resumes it).
    ``direction``: ``send`` trains Inkling's source weights against the receivers in
    ``targets``; ``receive`` trains Inkling's receiver head from the senders in ``targets``
    (default ``SENDERS``)."""

    import torch

    defaults = {1: (3e-4, 300, "cosine"), 2: (1e-5, 50, "constant")}[int(stage)]
    lr = defaults[0] if lr is None else lr
    warmup = defaults[1] if warmup is None else warmup
    schedule = defaults[2] if schedule is None else schedule
    folder = Path("/runs") / name
    folder.mkdir(parents=True, exist_ok=True)
    part = "source" if direction == "send" else "target"
    init_state = None
    if init_file:
        saved = torch.load(Path("/runs") / init_file, map_location="cpu")
        init_state = saved.get(part, saved)
    elif init:
        saved = torch.load(Path("/runs") / init / "latest.pt", map_location="cpu")
        init_state = saved.get(part, saved)
    if direction == "receive" and targets == ",".join(TARGETS):
        targets = ",".join(SENDERS)
    kind = Trainer if direction == "send" else ReceiverTrainer
    trainer = kind(targets.split(","), stage=stage, lr=lr, warmup=warmup, steps=steps,
                   schedule=schedule, weight_decay=weight_decay, clip=clip,
                   init_state=init_state, max_doc_tokens=max_doc_tokens)
    resumed = trainer.resume(folder)
    train_rows = _load_rows("train.jsonl", data_dir)
    if stage == 2:  # distillation needs answers; every prepared row has one
        train_rows = [row for row in train_rows if row["answer"]]
    held_out = _load_rows("eval.jsonl", data_dir)[:eval_rows]
    order = random.Random(seed).sample(range(len(train_rows)), len(train_rows))
    with open(folder / "log.jsonl", "a") as handle:
        _log(handle, {"start": True, "name": name, "stage": stage, "steps": steps,
                      "direction": direction, "data_dir": data_dir,
                      "max_doc_tokens": max_doc_tokens,
                      "gpu": torch.cuda.get_device_name(0),
                      "targets": trainer.targets, "lr": lr, "warmup": warmup,
                      "schedule": schedule, "resumed_at": trainer.step if resumed else None,
                      "init": init_file or init or None,
                      "trainable": sum(p.numel() for p in trainer.trainable)})
        runs.commit()
        if trainer.step == 0:
            _log(handle, trainer.evaluate(held_out))
            runs.commit()
        end = min(steps, stop_at) if stop_at else steps
        while trainer.step < end:
            row = train_rows[order[trainer.step % len(order)]]
            try:
                record = trainer.train_step(row)
            except torch.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                record = {"step": trainer.step, "skipped": row["id"], "error": str(error)[:200]}
                trainer.step += 1
            if record is not None:
                _log(handle, record)
            if trainer.step % save_every == 0:
                trainer.save(folder, snapshot=trainer.step % snapshot_every == 0)
            if trainer.step % eval_every == 0:
                _log(handle, trainer.evaluate(held_out))
                runs.commit()
        trainer.save(folder, snapshot=True)
        if trainer.step % eval_every:
            final = trainer.evaluate(held_out)
            _log(handle, final)
        else:  # evaluated at this step already
            final = {"step": trainer.step, "stage": stage, "done": True}
    runs.commit()
    # Free both GPUs for a following run in this container (smoke_run): the checkpointed
    # block methods hold reference cycles that only the collector breaks.
    import gc

    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return json.dumps(final)


@app.function(image=image, volumes={"/runs": runs}, timeout=15 * 60, cpu=2, memory=8192)
def export_weights(run: str = "ink-s2", state_file: str = "state-step1500.pt",
                   name: str = "inkling2-mini-source-step1500") -> str:
    """The trained Inkling tensors alone, in bf16, in the split format's ``source-<model>.pt``
    layout, with a manifest: what a user adds to the released checkpoint."""

    import torch

    saved = torch.load(Path("/runs") / run / state_file, map_location="cpu")
    state = {key: value.to(torch.bfloat16) for key, value in saved.get("source", saved).items()}
    out = Path("/runs") / run / "export"
    out.mkdir(exist_ok=True)
    torch.save(state, out / f"{name}.pt")
    manifest = {
        "model": LOOPED, "hf_id": "thinkingmachines/Inkling-2-Mini",
        "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        "streams": int(next(v for k, v in state.items() if ".states." in k).shape[0]),
        "translator": "RampPublic/speculative-encoding translator/ (PAPER7_D8_KLONLY_SEED1)",
        "trained_from": {"run": run, "state": state_file, "step": saved.get("step"),
                         "stage": saved.get("stage")},
        "recipe": "stage 1 (K/V fit) 3000 steps lr 3e-4 cosine over 17k; stage 2 (KL) 1500 "
                  "steps lr 1e-5; receivers ministral3-8b + qwen3-14b; shared blocks frozen",
        "parameters": sum(v.numel() for v in state.values()),
        "dtype": "bfloat16",
        "usage": "checkpoints.add_source(translator, 'inkling2-mini', SourceGeometry(49, 2304)); "
                 "checkpoints.load_source_state(translator, 'inkling2-mini', torch.load(path))",
    }
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    runs.commit()
    return json.dumps({**manifest, "bytes": (out / f"{name}.pt").stat().st_size})


# ---- Entrypoints -------------------------------------------------------------------------------

@app.local_entrypoint()
def export():
    print(export_weights.remote())


@app.local_entrypoint()
def prepare(train_rows: int = 30000, eval_rows: int = 60):
    print(prepare_data.remote(train_rows, eval_rows))


@app.function(image=image, gpu=f"{GPU}:2", volumes=VOLUMES, secrets=SECRETS,
              timeout=3 * 60 * 60, memory=196608)
def smoke_run() -> str:
    """A few steps of each stage with evaluation, in one container (one launch survives a
    dropped client with ``--detach``), to measure step time and memory."""

    first = train_run.local("smoke-s1", stage=1, steps=30, eval_every=30, save_every=30,
                            eval_rows=8)
    second = train_run.local("smoke-s2", stage=2, steps=20, eval_every=20, save_every=20,
                             eval_rows=8, init="smoke-s1")
    return json.dumps({"stage1": json.loads(first), "stage2": json.loads(second)})


@app.local_entrypoint()
def smoke():
    print(smoke_run.remote())


@app.local_entrypoint()
def prepare_long(train_rows: int = 12000, seed: int = 1, out_dir: str = "/runs/data-long"):
    print(prepare_long_data.remote(train_rows, seed, out_dir))


@app.function(image=image, gpu="H100", volumes=VOLUMES, secrets=SECRETS,
              timeout=24 * 60 * 60, memory=262144)
def train_run_single(name: str, stage: int = 2, steps: int = 625,
                     targets: str = "ministral3-8b,qwen3-14b,ministral3-14b",
                     lr: float = 2e-5, warmup: int = 25, schedule: str = "constant",
                     weight_decay: float = 1e-3, clip: float = 1.0, eval_every: int = 125,
                     save_every: int = 125, snapshot_every: int = 125,
                     init_file: str = "ink-s2/state-step1500.pt", eval_rows: int = 60,
                     seed: int = 0, stop_at: int = 250, data_dir: str = "/runs/data-long",
                     max_doc_tokens: int = 12288, batch_size: int = 4,
                     source_chunk: int = 64, skip_init_eval: bool = False) -> str:
    """Phase-batched sender training on ONE GPU (e.g. 1x H100 80 GB). ``steps`` are optimizer
    steps of ``batch_size`` docs each (e.g. 250 steps x 4 = 1,000 docs; 625 steps = 2,500 docs)."""

    import gc

    import torch

    folder = Path("/runs") / name
    folder.mkdir(parents=True, exist_ok=True)
    init_state = None
    if init_file:
        saved = torch.load(Path("/runs") / init_file, map_location="cpu")
        init_state = saved.get("source", saved)
    trainer = SingleGPUTrainer(
        targets.split(","), stage=stage, lr=lr, warmup=warmup, steps=steps, schedule=schedule,
        weight_decay=weight_decay, clip=clip, init_state=init_state,
        max_doc_tokens=max_doc_tokens, batch_size=batch_size, source_chunk=source_chunk)
    resumed = trainer.resume(folder)
    train_rows = _load_rows("train.jsonl", data_dir)
    if stage == 2:
        train_rows = [row for row in train_rows if row["answer"]]
    held_out = _load_rows("eval.jsonl", data_dir)[:eval_rows]
    order = random.Random(seed).sample(range(len(train_rows)), len(train_rows))

    with open(folder / "log.jsonl", "a") as handle:
        _log(handle, {"start": True, "single_gpu": True, "name": name, "stage": stage,
                      "steps": steps, "batch_size": batch_size, "source_chunk": source_chunk,
                      "resident_receivers": trainer.resident_receivers,
                      "data_dir": data_dir, "max_doc_tokens": max_doc_tokens,
                      "gpu": torch.cuda.get_device_name(0), "targets": trainer.targets,
                      "lr": lr, "warmup": warmup, "schedule": schedule,
                      "resumed_at": trainer.step if resumed else None,
                      "init": init_file or None,
                      "trainable": sum(p.numel() for p in trainer.trainable)})
        runs.commit()
        if trainer.step == 0 and not skip_init_eval:
            _log(handle, trainer.evaluate(held_out))
            runs.commit()
        end = min(steps, stop_at) if stop_at else steps
        while trainer.step < end:
            docs_remaining = (end - trainer.step) * batch_size
            chunk_n = min(source_chunk, docs_remaining)
            cursor = trainer.docs_seen
            chunk_rows = [train_rows[order[(cursor + i) % len(order)]] for i in range(chunk_n)]
            t_src = time.perf_counter()
            extracted = trainer.extract_source_rows(chunk_rows)
            _log(handle, {"source_chunk": len(extracted),
                          "source_seconds": round(time.perf_counter() - t_src, 2),
                          "at_step": trainer.step})
            for i in range(0, len(extracted), batch_size):
                if trainer.step >= end:
                    break
                batch = extracted[i : i + batch_size]
                record = trainer.train_batch(batch)
                if record is not None:
                    _log(handle, record)
                if trainer.step % save_every == 0:
                    trainer.save(folder, snapshot=trainer.step % snapshot_every == 0)
                if trainer.step % eval_every == 0:
                    _log(handle, trainer.evaluate(held_out))
                    runs.commit()
            del extracted
            gc.collect()
        trainer.save(folder, snapshot=True)
        if trainer.step % eval_every:
            final = trainer.evaluate(held_out)
            _log(handle, final)
        else:
            final = {"step": trainer.step, "docs": trainer.docs_seen, "stage": stage, "done": True}
    runs.commit()
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return json.dumps(final)


@app.local_entrypoint()
def train_single(name: str = "ink-s2-long", stage: int = 2, steps: int = 625,
                 targets: str = "ministral3-8b,qwen3-14b,ministral3-14b",
                 init_file: str = "ink-s2/state-step1500.pt", eval_every: int = 125,
                 stop_at: int = 250, save_every: int = 125, snapshot_every: int = 125,
                 data_dir: str = "/runs/data-long", max_doc_tokens: int = 12288,
                 batch_size: int = 4, source_chunk: int = 64, gpu: str = "H200",
                 lr: float = 2e-5, schedule: str = "constant", skip_init_eval: bool = False):
    print(train_run_single.with_options(gpu=gpu).remote(
        name, stage=stage, steps=steps, targets=targets, lr=lr, schedule=schedule,
        eval_every=eval_every, save_every=save_every, snapshot_every=snapshot_every,
        init_file=init_file, stop_at=stop_at, data_dir=data_dir,
        max_doc_tokens=max_doc_tokens, batch_size=batch_size, source_chunk=source_chunk,
        skip_init_eval=skip_init_eval))


@app.local_entrypoint()
def train(name: str, stage: int = 1, steps: int = 17000, targets: str = ",".join(TARGETS),
          init: str = "", init_file: str = "", eval_every: int = 1000, stop_at: int = 0,
          direction: str = "send", eval_rows: int = 60, save_every: int = 500,
          snapshot_every: int = 2000, data_dir: str = DATA, max_doc_tokens: int = 8192,
          gpu: str = GPU, lr: float | None = None, schedule: str | None = None):
    print(train_run.with_options(gpu=f"{gpu}:2").remote(
        name, stage=stage, steps=steps, targets=targets, init=init, init_file=init_file,
        eval_every=eval_every, stop_at=stop_at, direction=direction, eval_rows=eval_rows,
        save_every=save_every, snapshot_every=snapshot_every, data_dir=data_dir,
        max_doc_tokens=max_doc_tokens, lr=lr, schedule=schedule))
