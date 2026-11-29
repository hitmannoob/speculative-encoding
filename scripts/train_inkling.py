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


def _wiki_rows(split, count, rng):
    """Articles packed to a length drawn log-uniformly in [256, 8000] tokens (about four
    characters a token); the last ~1,000 characters become the continuation answer."""

    rows, articles = [], _wiki_articles(split)
    for index in range(count):
        budget = int(4 * 256 * (8000 / 256) ** rng.random())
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


# ---- Training ----------------------------------------------------------------------------------

def _load_rows(file):
    with open(f"{DATA}/{file}") as handle:
        return [json.loads(line) for line in handle]


class Trainer:
    """Everything one training container holds: Inkling on GPU 0; receivers, translator and
    optimizer on GPU 1."""

    def __init__(self, targets, *, stage, lr, warmup, steps, schedule, weight_decay, clip,
                 init_state=None):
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
        self.config = {**se_prompts.SERVING_CONFIG, "name": se_prompts.SERVING_ARM}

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
        questions = [r for r in rows if r["kind"] == "qa"][:qa_rows] + [
            {"source": "contract", "id": f"contract:{i}", "document": contract,
             "question": q, "answer": a, "kind": "qa"} for i, (q, a) in enumerate(CONTRACT)]
        qa = {}
        for row in questions:
            # Generation reads only the question's after_ids; the reference answer is graded.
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
                for arm, ids in (("translated", translated), ("native", native)):
                    text = tokenizer.decode(ids, skip_special_tokens=True)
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
                 init_state=None):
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
        self.config = {**se_prompts.SERVING_CONFIG, "name": se_prompts.SERVING_ARM}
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
              eval_rows: int = 60, seed: int = 0, stop_at: int = 0,
              direction: str = "send") -> str:
    """Stage 1 defaults: lr 3e-4, 300 warmup steps, cosine; stage 2: lr 1e-5, 50 warmup
    steps, constant (the released checkpoint's recipe). ``init``: a run name whose latest
    source weights start this run (stage 2 from stage 1). ``stop_at``: pause at this step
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
    if init:
        init_state = torch.load(Path("/runs") / init / "latest.pt", map_location="cpu")[part]
    if direction == "receive" and targets == ",".join(TARGETS):
        targets = ",".join(SENDERS)
    kind = Trainer if direction == "send" else ReceiverTrainer
    trainer = kind(targets.split(","), stage=stage, lr=lr, warmup=warmup, steps=steps,
                   schedule=schedule, weight_decay=weight_decay, clip=clip,
                   init_state=init_state)
    resumed = trainer.resume(folder)
    train_rows = _load_rows("train.jsonl")
    if stage == 2:  # distillation needs answers; every prepared row has one
        train_rows = [row for row in train_rows if row["answer"]]
    held_out = _load_rows("eval.jsonl")[:eval_rows]
    order = random.Random(seed).sample(range(len(train_rows)), len(train_rows))
    with open(folder / "log.jsonl", "a") as handle:
        _log(handle, {"start": True, "name": name, "stage": stage, "steps": steps,
                      "direction": direction,
                      "targets": trainer.targets, "lr": lr, "warmup": warmup,
                      "schedule": schedule, "resumed_at": trainer.step if resumed else None,
                      "init": init or None, "trainable": sum(p.numel() for p in
                                                             trainer.trainable)})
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
def train(name: str, stage: int = 1, steps: int = 17000, targets: str = ",".join(TARGETS),
          init: str = "", eval_every: int = 1000, stop_at: int = 0, direction: str = "send",
          eval_rows: int = 60, save_every: int = 500):
    print(train_run.remote(name, stage=stage, steps=steps, targets=targets, init=init,
                           eval_every=eval_every, stop_at=stop_at, direction=direction,
                           eval_rows=eval_rows, save_every=save_every))
