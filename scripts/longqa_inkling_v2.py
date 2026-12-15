"""Long-context sender v2: real reading-comprehension MC (QuALITY) + BoolQ + full 10-paragraph
8K-16K HotpotQA, holding out RACE 100% OOD, with offline 4-receiver failure mining and cosine LR.

From the project root, run each stage on Modal:

    python -m scripts.longqa_inkling_v2 prepare
    python -m scripts.longqa_inkling_v2 mine
    python -m scripts.longqa_inkling_v2 train
    python -m scripts.longqa_inkling_v2 evaluate --step 200

Design notes:
- RACE (`ehovy/race`) is NEVER loaded in prepare/mine/train: it remains a 100% OOD check on the
  frozen 7-peer suite (`data-atlantic-v1/questions.jsonl`).
- Starts from `ink-s2-longqa-v1/source-inkling2-mini-step100.pt` (92.03% 7-peer macro).
- Trains only Inkling's 86.9M sender parameters against all 4 full-attention catalog peers:
  `ministral3-8b`, `qwen3-14b`, `ministral3-14b`, `llama31-8b`.
- Context up to 16,384 tokens with automatic receiver-swap fallback if 4 resident receivers OOM.
- Offline failure mining scores the candidate pool once with the init checkpoint (resumable),
  then builds a failure-enriched training set (~60% mined-failure docs + ~40% balanced anchor)
  and reuses pre-mined failure tags for 3x loss weighting without redundant greedy rollouts
  inside the training loop.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

from scripts import atlantic_inkling as reference
from scripts import eval_inkling as ev
from scripts import train_inkling as train
from scripts.atlantic_inkling import digest, key, norm, read_rows, write_rows
from scripts.longqa_inkling import answer_type, pack

app = modal.App("inkling-longqa-v2").include(ev.app)
ROOT = Path("/runs")
DATA = ROOT / "data-ink-longqa-v2"
RUN = ROOT / "ink-s2-longqa-v2"
INIT = ROOT / "ink-s2-longqa-v1/source-inkling2-mini-step100.pt"
V1_RUN = "ink-s2-longqa-v1"
V1_STATE = "source-inkling2-mini-step100.pt"
TARGETS = ("ministral3-8b", "qwen3-14b", "ministral3-14b", "llama31-8b")

SEED = 20261214
MAX_DOC = 16384
STEPS, BATCH, CHUNK, INTERVAL = 250, 4, 12, 50
LR, WARMUP, SCHEDULE = 5e-6, 15, "cosine"
FAILURE_WEIGHT = 3.0
FAILURE_SHARE = 0.60

# Candidate pool targets (before offline failure mining) and final training mix (1,000 docs).
# RACE is intentionally absent: held out 100% OOD.
CANDIDATE_POOL = {
    "quality": 420,           # up to 2 disjoint 4-question groups per unique QuALITY train story
    "hard_hotpot_16k": 800,   # 2 full 10-para HotpotQA items packed into 8K-16K WikiText filler
    "boolq_long": 500,        # 3 BoolQ passages packed into 4K-12K WikiText filler
    "short_anchor": 500,      # <4K mix of full 10-para HotpotQA, SQuAD distractor pairs, BoolQ
}
TRAIN_MIX = {
    "quality": 280,
    "hard_hotpot_16k": 340,
    "boolq_long": 180,
    "short_anchor": 200,
}
EVAL_16K_COUNT = 16


# ---- Strict leak-free exclusions ---------------------------------------------------------------

def doc_fingerprint(text: str) -> str:
    return hashlib.sha1(norm(text[:600]).encode("utf-8")).hexdigest()[:16]


def exclusions(*, include_hf_validation: bool = True):
    """Collect every held-out / previously used ID, normalized question, and article prefix
    across all run directories (and optionally HF validation splits; RACE is never loaded)."""
    from datasets import load_dataset

    ids, questions, articles = set(), {norm(q) for q, _ in train.CONTRACT}, set()

    def block_text(text: str):
        if text and len(text.strip()) >= 80:
            articles.add(doc_fingerprint(text))

    def block_question(q: str):
        if not q:
            return
        head = q.split("\n\n")[0].split("\n")[0]
        for suffix in (ev.SHORT, ev.YESNO, ev.CHOICE):
            head = head.removesuffix(suffix).removesuffix(suffix.strip())
        n = norm(head)
        if n:
            questions.add(n)

    for folder in ("data", "data-long", "data-atlantic-v1", "data-ink-longqa-v1"):
        for split in ("eval", "train", "probe"):
            p = ROOT / folder / f"{split}.jsonl"
            if not p.exists():
                continue
            for r in read_rows(p):
                ids.add(key(r))
                block_question(r.get("question", ""))
                for q in r.get("queries", ()):
                    ids.add(key({"id": q["id"]}))
                    block_question(q.get("question", ""))
                if split == "eval":
                    block_text(r.get("document", ""))

    frozen = ROOT / "data-atlantic-v1/questions.jsonl"
    if frozen.exists():
        for r in read_rows(frozen):
            ids.add(key(r))
            block_question(r.get("question", ""))
            block_text(r.get("document", ""))

    for folder in ("ink-s2", "ink-s2-long", "recv-s2", "data-atlantic-v1"):
        for path in (ROOT / folder).glob("*suite-*.jsonl"):
            for r in read_rows(path):
                ids.add(key(r))
                block_question(r.get("question", ""))

    if include_hf_validation:
        # Explicitly block HF validation splits of every training dataset family.
        for item in load_dataset("emozilla/quality", split="validation"):
            block_text(item["article"])
            block_question(item["question"])
        for item in load_dataset("google/boolq", split="validation"):
            block_text(item["passage"])
            block_question(item["question"])
        for item in load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"):
            ids.add(item["id"])
            block_question(item["question"])
        for item in load_dataset("rajpurkar/squad", split="validation"):
            ids.add(item["id"])
            block_question(item["question"])

    return ids, questions, articles


# ---- Candidate pool builders (ZERO RACE) -------------------------------------------------------

def _format_quality_query(item, idx: int) -> dict:
    options = ev._options(item["options"])
    answer = item["answer"]
    gold = answer if isinstance(answer, str) and answer.isalpha() else ev.LETTERS[int(answer)]
    listed = "\n".join(f"{ev.LETTERS[k]}) {text}" for k, text in enumerate(options))
    return {
        "id": f"quality-train-{idx}",
        "question": f"{item['question'].strip()}\n\n{listed}\n\n{ev.CHOICE.strip()}",
        "gold": gold,
        "letters": ev.LETTERS[:len(options)],
        "grade": "choice",
    }


def _format_boolq_query(item, idx: int) -> dict:
    q = item["question"].strip().capitalize().rstrip("?") + "?"
    return {
        "id": f"boolq-train-{idx}",
        "question": q + ev.YESNO,
        "gold": "yes" if item["answer"] else "no",
        "grade": "yesno",
    }


def _format_short_query(ident: str, question: str, answer: str) -> dict:
    return {
        "id": ident,
        "question": question.strip() + ev.SHORT,
        "gold": answer.strip(),
        "grade": "short",
    }


def build_quality_candidates(rng, tok, blocked_questions, blocked_articles, limit: int):
    """Real ~5K-token QuALITY train stories grouped into disjoint 4-question docs."""
    from datasets import load_dataset

    ds = load_dataset("emozilla/quality", split="train")
    by_article: dict[str, tuple[str, list[dict]]] = {}
    seen_q = set(blocked_questions)

    for i, item in enumerate(ds):
        article = item["article"].strip()
        fp = doc_fingerprint(article)
        if fp in blocked_articles:
            continue
        q_norm = norm(item["question"])
        if not q_norm or q_norm in seen_q:
            continue
        seen_q.add(q_norm)
        q = _format_quality_query(item, i)
        if fp not in by_article:
            by_article[fp] = (article, [])
        by_article[fp][1].append(q)

    articles = list(by_article.items())
    rng.shuffle(articles)
    rows = []
    # Pass 0..2: disjoint 4-question groups per unique story so we reach limit without duplicating Qs.
    for pass_idx in (0, 1, 2):
        for fp, (article, qs) in articles:
            if len(rows) >= limit:
                return rows
            if pass_idx == 0:
                rng.shuffle(qs)
            start = pass_idx * 4
            group = qs[start:start + 4]
            if len(group) < 2:
                continue
            tokens = len(tok.encode(article, add_special_tokens=False))
            if not 512 <= tokens <= MAX_DOC - 256:
                continue
            rows.append({
                "source": "longqa_v2",
                "id": f"quality:{fp}-g{pass_idx}",
                "article_fp": fp,
                "document": article,
                "kind": "quality",
                "queries": group,
                "tokens": tokens,
                "question": group[0]["question"],
                "answer": group[0]["gold"],
            })
    return rows


def build_hotpot_candidates(rng, tok, filler, blocked_ids, blocked_questions,
                            long_limit: int, short_limit: int):
    """Full 10-paragraph HotpotQA distractor docs (2 gold + 8 topical distractors per item).
    - ``hard_hotpot_16k``: 2 full HotpotQA items interleaved into 8K-16K WikiText filler.
    - ``short_anchor`` (hotpot slice): 2 full HotpotQA items concatenated (<4K tokens).
    """
    from datasets import load_dataset

    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    used_q = set(blocked_questions)
    used_id = set(blocked_ids)
    items = []

    for i in rng.sample(range(len(hotpot)), len(hotpot)):
        if len(items) >= 2 * (long_limit + short_limit) + 200:
            break
        r = hotpot[i]
        a = r["answer"].strip()
        qn = norm(r["question"])
        if (r["id"] in used_id or qn in used_q or not 2 <= len(a) <= 65
                or norm(a) in {"yes", "no", "a", "an", "the", ""}):
            continue
        paras = [f"{t}\n{''.join(s)}" for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
        if len(paras) < 6:
            continue
        doc = "\n\n".join(paras)
        if norm(a) not in norm(doc):
            continue
        used_id.add(r["id"])
        used_q.add(qn)
        items.append((_format_short_query(r["id"], r["question"], a), paras))

    cursor = 0
    long_rows, short_rows = [], []

    # 8K-16K hard multi-hop docs (half 8K-12K, half 12K-16K)
    for idx in range(long_limit):
        if cursor + 1 >= len(items):
            break
        (q1, p1), (q2, p2) = items[cursor], items[cursor + 1]
        cursor += 2
        # Group into 4 multi-paragraph blocks (5 paras each) so topical distractors stay clustered
        # around evidence while spreading across distant positions in the 8K-16K document.
        rng.shuffle(p1)
        rng.shuffle(p2)
        blocks = [
            "\n\n".join(p1[:len(p1) // 2]),
            "\n\n".join(p2[:len(p2) // 2]),
            "\n\n".join(p1[len(p1) // 2:]),
            "\n\n".join(p2[len(p2) // 2:]),
        ]
        target = rng.randint(8192, 12288) if idx % 2 == 0 else rng.randint(12288, MAX_DOC - 256)
        if sum(len(tok.encode(b, add_special_tokens=False)) for b in blocks) >= target - 256:
            continue
        doc = pack(blocks, target, tok, filler, rng).strip()
        tokens = len(tok.encode(doc, add_special_tokens=False))
        if not 7500 <= tokens <= MAX_DOC:
            continue
        long_rows.append({
            "source": "longqa_v2",
            "id": f"hard_hotpot_16k:{q1['id']}",
            "article_fp": doc_fingerprint(doc),
            "document": doc,
            "kind": "hard_hotpot_16k",
            "queries": [q1, q2],
            "tokens": tokens,
            "question": q1["question"],
            "answer": q1["gold"],
        })

    # Short full-10-para HotpotQA anchor (<4K)
    while len(short_rows) < short_limit and cursor + 1 < len(items):
        (q1, p1), (q2, p2) = items[cursor], items[cursor + 1]
        cursor += 2
        paras = list(p1) + list(p2)
        rng.shuffle(paras)
        doc = "\n\n".join(paras).strip()
        tokens = len(tok.encode(doc, add_special_tokens=False))
        if tokens >= 4096:
            # Fall back to single 10-para item if pair is too long
            doc = "\n\n".join(p1).strip()
            tokens = len(tok.encode(doc, add_special_tokens=False))
            if tokens >= 4096:
                continue
            qs = [q1]
        else:
            qs = [q1, q2]
        short_rows.append({
            "source": "longqa_v2",
            "id": f"short_hotpot:{q1['id']}",
            "article_fp": doc_fingerprint(doc),
            "document": doc,
            "kind": "short_anchor",
            "queries": qs,
            "tokens": tokens,
            "question": qs[0]["question"],
            "answer": qs[0]["gold"],
        })

    return long_rows, short_rows


def build_boolq_candidates(rng, tok, filler, blocked_questions, blocked_articles,
                           long_limit: int, short_limit: int):
    """Real BoolQ train passages: 3 passages packed into 4K-12K filler + short 2-passage anchor."""
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="train")
    used_q = set(blocked_questions)
    used_fp = set(blocked_articles)
    yes_items, no_items = [], []

    for i in rng.sample(range(len(ds)), len(ds)):
        item = ds[i]
        passage = item["passage"].strip()
        fp = doc_fingerprint(passage)
        qn = norm(item["question"])
        if not passage or len(passage) < 120 or fp in used_fp or qn in used_q:
            continue
        used_fp.add(fp)
        used_q.add(qn)
        entry = (_format_boolq_query(item, i), passage)
        (yes_items if item["answer"] else no_items).append(entry)

    # Interleave yes and no for balanced label distribution.
    items = []
    for y, n in zip(yes_items, no_items):
        items.extend((y, n))
    cursor = 0

    long_rows, short_rows = [], []
    while len(long_rows) < long_limit and cursor + 2 < len(items):
        batch = items[cursor:cursor + 3]
        cursor += 3
        qs = [q for q, _ in batch]
        blocks = [p for _, p in batch]
        target = rng.randint(4352, 12032)
        if sum(len(tok.encode(b, add_special_tokens=False)) for b in blocks) >= target - 256:
            continue
        doc = pack(blocks, target, tok, filler, rng).strip()
        tokens = len(tok.encode(doc, add_special_tokens=False))
        if not 4096 <= tokens <= 12288:
            continue
        long_rows.append({
            "source": "longqa_v2",
            "id": f"boolq_long:{qs[0]['id']}",
            "article_fp": doc_fingerprint(doc),
            "document": doc,
            "kind": "boolq_long",
            "queries": qs,
            "tokens": tokens,
            "question": qs[0]["question"],
            "answer": qs[0]["gold"],
        })

    while len(short_rows) < short_limit and cursor + 1 < len(items):
        batch = items[cursor:cursor + 2]
        cursor += 2
        qs = [q for q, _ in batch]
        doc = "\n\n".join(p for _, p in batch).strip()
        tokens = len(tok.encode(doc, add_special_tokens=False))
        if tokens >= 4096:
            continue
        short_rows.append({
            "source": "longqa_v2",
            "id": f"short_boolq:{qs[0]['id']}",
            "article_fp": doc_fingerprint(doc),
            "document": doc,
            "kind": "short_anchor",
            "queries": qs,
            "tokens": tokens,
            "question": qs[0]["question"],
            "answer": qs[0]["gold"],
        })

    return long_rows, short_rows


def build_squad_short_anchor(rng, tok, blocked_ids, blocked_questions, limit: int):
    """Short same-article SQuAD distractor pairs (<4K tokens) to preserve short extractive QA."""
    from datasets import load_dataset

    squad = load_dataset("rajpurkar/squad", split="train")
    groups = defaultdict(list)
    used_q = set(blocked_questions)
    used_ctx = set()

    for i in rng.sample(range(len(squad)), len(squad)):
        r = squad[i]
        a = r["answers"]["text"][0].strip()
        qn = norm(r["question"])
        if (r["id"] in blocked_ids or qn in used_q or not 2 <= len(a) <= 60
                or norm(a) in {"a", "an", "the", ""} or a not in r["context"]
                or len(r["context"]) > 2800 or f" {norm(a)} " in f" {qn} "):
            continue
        groups[r["title"], answer_type(a)].append((r, a))

    rows = []
    keys = list(groups)
    rng.shuffle(keys)
    for k in keys:
        if len(rows) >= limit:
            break
        pool = groups[k]
        for first in pool:
            r1, a1 = first
            if norm(r1["question"]) in used_q or r1["context"] in used_ctx:
                continue
            second = next(
                (p for p in pool if p[0]["context"] != r1["context"]
                 and p[0]["context"] not in used_ctx
                 and norm(p[0]["question"]) not in used_q
                 and norm(p[0]["question"]) != norm(r1["question"])
                 and norm(a1) not in norm(p[0]["context"])
                 and norm(p[1]) not in norm(r1["context"])),
                None,
            )
            if not second:
                continue
            r2, a2 = second
            used_q.update((norm(r1["question"]), norm(r2["question"])))
            used_ctx.update((r1["context"], r2["context"]))
            doc = f"{r1['context']}\n\n{r2['context']}".strip()
            tokens = len(tok.encode(doc, add_special_tokens=False))
            if tokens >= 4096:
                continue
            q1 = _format_short_query(r1["id"], r1["question"], a1)
            q2 = _format_short_query(r2["id"], r2["question"], a2)
            rows.append({
                "source": "longqa_v2",
                "id": f"short_squad:{r1['id']}",
                "article_fp": doc_fingerprint(doc),
                "document": doc,
                "kind": "short_anchor",
                "queries": [q1, q2],
                "tokens": tokens,
                "question": q1["question"],
                "answer": q1["gold"],
            })
            break
    return rows


def build_eval_16k(rng, tok, blocked_ids, blocked_questions, count: int):
    """Held-out 12K-16K validation slice from HotpotQA validation + WikiText validation
    (strictly disjoint from the frozen test suite and data-long/eval.jsonl)."""
    from datasets import load_dataset

    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    filler = tok.encode(
        "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                             split="validation")["text"]),
        add_special_tokens=False,
    )
    rows = []
    used_id = set(blocked_ids)
    used_q = set(blocked_questions)
    for i in rng.sample(range(len(hotpot)), len(hotpot)):
        if len(rows) >= count:
            break
        item = hotpot[i]
        a = item["answer"].strip()
        qn = norm(item["question"])
        if item["id"] in used_id or qn in used_q or not a:
            continue
        evidence = ev._hotpot_document(item)
        target = rng.randint(13312, 16128)
        doc = pack([evidence], target, tok, filler, rng).strip()
        tokens = len(tok.encode(doc, add_special_tokens=False))
        if not 12288 <= tokens <= MAX_DOC:
            continue
        used_id.add(item["id"])
        used_q.add(qn)
        rows.append({
            "source": "eval_long16k",
            "id": f"eval16k:{item['id']}",
            "document": doc,
            "question": item["question"].strip() + ev.SHORT,
            "answer": a,
            "gold": a,
            "grade": "short",
            "kind": "long_16k",
            "tokens": tokens,
        })
    return rows


@app.function(image=train.image, volumes=train.VOLUMES, secrets=train.SECRETS, cpu=4,
              memory=24576, timeout=3600)
def prepare(overwrite: bool = False):
    from transformers import AutoTokenizer

    if (DATA / "candidates_manifest.json").exists() and not overwrite:
        raise FileExistsError(DATA)
    tok = AutoTokenizer.from_pretrained(train.INKLING_DIR)
    rng = random.Random(SEED)

    # First block only previously used / frozen-suite items so we can draw 16 fresh
    # HotpotQA validation docs for eval_long16k.jsonl without overlapping any suite.
    suite_ids, suite_questions, _ = exclusions(include_hf_validation=False)
    eval_16k = build_eval_16k(rng, tok, suite_ids, suite_questions, EVAL_16K_COUNT)
    if len(eval_16k) != EVAL_16K_COUNT:
        raise ValueError(f"Expected {EVAL_16K_COUNT} eval_16k docs, got {len(eval_16k)}")

    # Now block ALL HF validation splits + prior runs before building the training pool.
    blocked_ids, blocked_questions, blocked_articles = exclusions(include_hf_validation=True)
    for r in eval_16k:
        blocked_ids.add(key(r))
        blocked_questions.add(norm(r["question"].removesuffix(ev.SHORT)))
    print("Excluded:", len(blocked_ids), "ids,", len(blocked_questions), "questions,",
          len(blocked_articles), "articles", flush=True)

    filler = []
    for r in read_rows(ROOT / "data-long/train.jsonl"):
        if r["source"] == "wikitext":
            filler.extend(tok.encode(r["document"] + "\n\n", add_special_tokens=False))

    quality_rows = build_quality_candidates(
        rng, tok, blocked_questions, blocked_articles, CANDIDATE_POOL["quality"])
    print("Built quality candidates:", len(quality_rows), flush=True)

    hotpot_long, hotpot_short = build_hotpot_candidates(
        rng, tok, filler, blocked_ids, blocked_questions,
        CANDIDATE_POOL["hard_hotpot_16k"], 200)
    print("Built hotpot candidates: long=", len(hotpot_long), "short=", len(hotpot_short), flush=True)

    boolq_long, boolq_short = build_boolq_candidates(
        rng, tok, filler, blocked_questions, blocked_articles,
        CANDIDATE_POOL["boolq_long"], 150)
    print("Built boolq candidates: long=", len(boolq_long), "short=", len(boolq_short), flush=True)

    squad_short = build_squad_short_anchor(rng, tok, blocked_ids, blocked_questions, 150)
    print("Built squad short candidates:", len(squad_short), flush=True)

    candidates = quality_rows + hotpot_long + boolq_long + hotpot_short + boolq_short + squad_short
    rng.shuffle(candidates)

    # Sanity check: zero RACE, zero duplicate query IDs, all within MAX_DOC.
    seen_qids = set()
    for r in candidates:
        assert "race" not in r["id"].lower(), r["id"]
        assert 1 <= r["tokens"] <= MAX_DOC, (r["id"], r["tokens"])
        for q in r["queries"]:
            if q["id"] in seen_qids:
                raise ValueError(f"Duplicate query ID: {q['id']}")
            seen_qids.add(q["id"])

    DATA.mkdir(exist_ok=True)
    write_rows(DATA / "candidates.jsonl", candidates)
    write_rows(DATA / "eval_long16k.jsonl", eval_16k)
    shutil.copyfile(ROOT / "data-long/eval.jsonl", DATA / "eval.jsonl")

    counts = Counter(r["kind"] for r in candidates)
    lengths = [r["tokens"] for r in candidates]
    manifest = {
        "seed": SEED,
        "ood_held_out": "race",
        "init": str(INIT),
        "init_sha256": digest(INIT),
        "candidates": dict(counts),
        "total_docs": len(candidates),
        "total_queries": len(seen_qids),
        "over_8192": sum(n > 8192 for n in lengths),
        "over_12288": sum(n > 12288 for n in lengths),
        "max_tokens": max(lengths),
        "eval_long16k_count": len(eval_16k),
        "sha256": {p.name: digest(p) for p in DATA.glob("*.jsonl")},
    }
    (DATA / "candidates_manifest.json").write_text(json.dumps(manifest, indent=2))
    train.runs.commit()
    return manifest


# ---- Stage 2: Offline 4-receiver failure mining + failure-enriched selection -------------------

def select_training_set(candidates: list[dict], mined_by_id: dict[str, dict],
                        mix: dict[str, int] = TRAIN_MIX, *,
                        failure_share: float = FAILURE_SHARE,
                        seed: int = SEED) -> tuple[list[dict], dict]:
    """Select ``sum(mix.values())`` training documents from scored candidates:
    - Up to ``failure_share`` of each bucket comes from docs with >=1 true failure
      (``native=True and translated=False``), ranked by failure count across receivers
      (prioritizing docs with failures on multiple receivers or on ``llama31-8b``/``ministral3-14b``).
    - The rest comes from non-failure anchor docs in the same bucket (preferring docs where
      native gets at least one question right so teacher logprobs are sharp).
    - Attaches ``q["failed_on"] = {receiver: bool}`` to every query for fast weighted KL training.
    """
    rng = random.Random(seed)
    by_kind = defaultdict(list)
    for row in candidates:
        m = mined_by_id.get(row["id"])
        if m is None:
            continue
        by_kind[row["kind"]].append((row, m))

    selected = []
    stats = {}

    def priority_key(item):
        row, m = item
        # Rank by: total failures, unique failing receivers, llama31/m14 bonus, random tiebreak.
        bonus = sum(1 for r in ("llama31-8b", "ministral3-14b") if m["receiver_failures"].get(r, 0) > 0)
        return (m["failures"], len([v for v in m["receiver_failures"].values() if v > 0]),
                bonus, rng.random())

    for kind, quota in mix.items():
        pool = by_kind[kind]
        if len(pool) < quota:
            raise ValueError(f"Bucket {kind} has only {len(pool)} scored candidates, need {quota}")
        failing = [it for it in pool if it[1]["failures"] > 0]
        clean = [it for it in pool if it[1]["failures"] == 0]
        failing.sort(key=priority_key, reverse=True)
        # Prefer clean docs with >=1 native hit over all-wrong docs.
        clean_good = [it for it in clean if it[1]["native_hits"] > 0]
        clean_rest = [it for it in clean if it[1]["native_hits"] == 0]
        rng.shuffle(clean_good)
        rng.shuffle(clean_rest)
        clean_ordered = clean_good + clean_rest

        n_fail = min(len(failing), int(round(quota * failure_share)))
        n_clean = quota - n_fail
        if n_clean > len(clean_ordered):
            n_clean = len(clean_ordered)
            n_fail = quota - n_clean
        chosen = failing[:n_fail] + clean_ordered[:n_clean]
        assert len(chosen) == quota, (kind, len(chosen), quota)

        bucket_failures = 0
        bucket_checks = 0
        for row, m in chosen:
            enriched = dict(row)
            enriched["queries"] = []
            for q in row["queries"]:
                q_copy = dict(q)
                q_copy["failed_on"] = dict(m["query_failures"].get(q["id"], {}))
                enriched["queries"].append(q_copy)
            enriched["mined_failures"] = m["failures"]
            selected.append(enriched)
            bucket_failures += m["failures"]
            bucket_checks += m["checks"]

        stats[kind] = {
            "pool": len(pool),
            "pool_with_failure": len(failing),
            "selected": quota,
            "selected_with_failure": n_fail,
            "selected_failure_checks": bucket_failures,
            "selected_total_checks": bucket_checks,
            "selected_failure_rate": round(bucket_failures / max(1, bucket_checks), 4),
        }

    rng.shuffle(selected)
    return selected, stats


@app.function(image=train.image, gpu="B200", volumes=train.VOLUMES, secrets=train.SECRETS,
              timeout=12 * 3600, memory=262144, scaledown_window=10, max_containers=1)
def mine():
    """Score every candidate doc once with the init checkpoint across all 4 receivers (resumable),
    then build ``DATA / 'train.jsonl'`` with ~60% mined-failure docs and ~40% anchor docs."""
    import torch
    from speculative_encoding.models import generation_config
    from speculative_encoding.translator import copy_cache

    cand_manifest = json.loads((DATA / "candidates_manifest.json").read_text())
    if digest(INIT) != cand_manifest["init_sha256"]:
        raise ValueError("Init checkpoint changed since prepare")
    candidates = list(read_rows(DATA / "candidates.jsonl"))
    mined_path = DATA / "mined.jsonl"

    done: dict[str, dict] = {}
    if mined_path.exists():
        for r in read_rows(mined_path):
            done[r["id"]] = r
    print(f"Mining {len(candidates)} candidates ({len(done)} already scored)", flush=True)

    todo = [r for r in candidates if r["id"] not in done]
    if todo:
        trainer = train.SingleGPUTrainer(
            TARGETS, stage=2, lr=LR, warmup=WARMUP, steps=STEPS, schedule=SCHEDULE,
            weight_decay=1e-3, clip=1.0,
            init_state=torch.load(INIT, map_location="cpu", weights_only=True),
            max_doc_tokens=MAX_DOC, batch_size=BATCH, source_chunk=CHUNK)
        eos_by_key = {k: generation_config(trainer.receivers[k][0].model)["eos_token_ids"]
                      for k in TARGETS}
        prompts = trainer.se_prompts

        started = time.perf_counter()
        with mined_path.open("a") as handle:
            for pos in range(0, len(todo), CHUNK):
                batch_rows = todo[pos:pos + CHUNK]
                items = trainer.extract_source_rows(batch_rows)
                if trainer.resident_receivers:
                    trainer.load_receivers_to_gpu()

                records = {
                    row["id"]: {
                        "id": row["id"], "kind": row["kind"], "tokens": row["tokens"],
                        "checks": 0, "native_hits": 0, "translated_hits": 0,
                        "failures": 0, "gained": 0,
                        "receiver_failures": {k: 0 for k in TARGETS},
                        "query_failures": {q["id"]: {} for q in row["queries"]},
                    }
                    for row, _, _ in items
                }

                for rkey in TARGETS:
                    interface, tokenizer = trainer.receivers[rkey]
                    swap = not trainer.resident_receivers
                    if swap:
                        interface.model.to(trainer.device)
                    eos = eos_by_key[rkey]
                    try:
                        for row, samples, rows_cpu in items:
                            sample = samples.get(rkey)
                            if sample is None:
                                continue
                            rec = records[row["id"]]
                            with torch.no_grad():
                                rows_gpu = rows_cpu.to(trainer.device, non_blocking=True)
                                target = sample.target
                                header = target.header_ids
                                doc_ids = torch.tensor(target.doc_ids, device=trainer.device)
                                doc = prompts.document_tensors(sample, rows_gpu, interface, trainer.device)
                                header_cache = interface.native_prefix(torch.tensor(header, device=trainer.device))
                                prepared = trainer.training.Prepared(rkey, doc, header, doc_ids, header_cache)
                                hidden = trainer.training.translate(
                                    trainer.translator, train.LOOPED, prepared, interface)
                                translated, _ = interface.write_prefix(
                                    doc_ids, hidden, header_cache, doc.target_positions)
                                native = interface.native_prefix(
                                    torch.tensor(header + target.doc_ids, device=trainer.device))
                                start = len(header) + len(target.doc_ids)

                                for q in row["queries"]:
                                    chat = prompts.chat_row("longqa", q["id"], "",
                                                            question=q["question"], target=q["gold"])
                                    rendered = prompts.render(tokenizer, chat, include_document=False)
                                    if (rendered.header_ids != header or not rendered.after_ids
                                            or not rendered.target_ids):
                                        continue
                                    after = torch.tensor(rendered.after_ids, device=trainer.device)
                                    max_tok = 8 if q["grade"] in {"choice", "yesno"} else 32
                                    nat_ids = interface.greedy(copy_cache(native), after, start,
                                                               max_new_tokens=max_tok, eos_token_ids=eos)
                                    tr_ids = interface.greedy(copy_cache(translated), after, start,
                                                              max_new_tokens=max_tok, eos_token_ids=eos)
                                    nat_ok = bool(ev._grade(
                                        q, tokenizer.decode(nat_ids, skip_special_tokens=True))["correct"])
                                    tr_ok = bool(ev._grade(
                                        q, tokenizer.decode(tr_ids, skip_special_tokens=True))["correct"])
                                    failed = nat_ok and not tr_ok
                                    rec["checks"] += 1
                                    rec["native_hits"] += int(nat_ok)
                                    rec["translated_hits"] += int(tr_ok)
                                    rec["failures"] += int(failed)
                                    rec["gained"] += int(tr_ok and not nat_ok)
                                    if failed:
                                        rec["receiver_failures"][rkey] += 1
                                    rec["query_failures"][q["id"]][rkey] = failed
                                del rows_gpu, doc_ids, doc, header_cache, prepared, hidden, translated, native
                    finally:
                        if swap:
                            interface.model.to("cpu")
                            torch.cuda.empty_cache()

                for row, _, _ in items:
                    rec = records[row["id"]]
                    done[row["id"]] = rec
                    handle.write(json.dumps(rec) + "\n")
                handle.flush()
                train.runs.commit()
                elapsed = time.perf_counter() - started
                print(f"Mined {len(done)}/{len(candidates)} docs ({elapsed:.0f}s elapsed)", flush=True)
                del items

    # Summarize full pool mining stats and build train.jsonl.
    pool_by_kind = defaultdict(lambda: Counter())
    pool_by_recv = Counter()
    for rec in done.values():
        c = pool_by_kind[rec["kind"]]
        c["docs"] += 1
        c["docs_with_failure"] += int(rec["failures"] > 0)
        c["checks"] += rec["checks"]
        c["native_hits"] += rec["native_hits"]
        c["translated_hits"] += rec["translated_hits"]
        c["failures"] += rec["failures"]
        c["gained"] += rec["gained"]
        for rkey, cnt in rec["receiver_failures"].items():
            pool_by_recv[rkey] += cnt

    selected, sel_stats = select_training_set(candidates, done, TRAIN_MIX,
                                              failure_share=FAILURE_SHARE, seed=SEED)
    write_rows(DATA / "train.jsonl", selected)

    manifest = {
        "seed": SEED,
        "ood_held_out": "race",
        "init": str(INIT),
        "init_sha256": digest(INIT),
        "targets": list(TARGETS),
        "failure_share": FAILURE_SHARE,
        "mix": TRAIN_MIX,
        "train_docs": len(selected),
        "train_queries": sum(len(r["queries"]) for r in selected),
        "pool_summary": {k: dict(v) for k, v in pool_by_kind.items()},
        "pool_failures_by_receiver": dict(pool_by_recv),
        "selection_summary": sel_stats,
        "sha256": {p.name: digest(p) for p in DATA.glob("*.jsonl")},
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    train.runs.commit()
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


# ---- Stage 3: 4-target B200 training with pre-mined failure weighting & OOM swap fallback ------

def query_weight(failed: bool) -> float:
    return FAILURE_WEIGHT if failed else 1.0


class LongQAV2Trainer(train.SingleGPUTrainer):
    """Shared translated prefix per document/receiver, pre-mined failure weighting (no greedy
    decoding inside the training loop), and automatic OOM fallback to per-receiver CPU swapping."""

    def _document_loss(self, row, key, sample, rows_gpu):
        from speculative_encoding.translator import copy_cache

        torch, prompts = self.torch, self.se_prompts
        interface, tokenizer = self.receivers[key]
        if len(sample.source.doc_ids) != row["tokens"]:
            raise ValueError(f"Source truncated or retokenized: {row['id']}")
        target = sample.target
        header = target.header_ids
        device = self.device
        doc_ids = torch.tensor(target.doc_ids, device=device)
        doc = prompts.document_tensors(sample, rows_gpu, interface, device)
        header_cache = interface.native_prefix(torch.tensor(header, device=device))
        prepared = self.training.Prepared(key, doc, header, doc_ids, header_cache)
        hidden = self.training.translate(self.translator, train.LOOPED, prepared, interface)
        translated, _ = interface.write_prefix(doc_ids, hidden, header_cache, doc.target_positions)
        with torch.no_grad():
            native = interface.native_prefix(torch.tensor(header + target.doc_ids, device=device))
        start = len(header) + len(target.doc_ids)

        losses = []
        for q in row["queries"]:
            chat = prompts.chat_row("longqa", q["id"], "", question=q["question"], target=q["gold"])
            rendered = prompts.render(tokenizer, chat, include_document=False)
            if rendered.header_ids != header or not rendered.after_ids or not rendered.target_ids:
                raise ValueError(f"Unexpected question layout: {q['id']}")
            after = rendered.after_ids
            ids = torch.tensor(rendered.continuation_ids, device=device)
            positions = torch.arange(start, start + len(ids), device=device)
            first = len(after) - 1

            def answer_logprobs(prefix):
                out = interface.forward(ids, positions, copy_cache(prefix))
                logits = interface.logits(out[first:first + len(rendered.target_ids)])
                return logits.float().log_softmax(-1)

            with torch.no_grad():
                teacher = answer_logprobs(native)
            student = answer_logprobs(translated)
            kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
            failed = bool(q.get("failed_on", {}).get(key, False))
            w = query_weight(failed)
            self.step_checks += 1
            self.step_upweighted += int(failed)
            losses.append(w * kl)
        return torch.stack(losses).mean()

    def train_batch(self, batch_items):
        """Like ``SingleGPUTrainer.train_batch``, but automatically falls back from resident
        receivers to one-at-a-time GPU swapping on OOM (e.g. 4 receivers + 16K backward)."""
        torch, training = self.torch, self.training
        started = time.perf_counter()
        self.step_checks = 0
        self.step_upweighted = 0
        if self.resident_receivers:
            self.load_receivers_to_gpu()

        per_target_grads = {}
        per_target_losses = {}
        skipped = []
        oom_fallback = False

        for rkey in self.targets:
            interface, _ = self.receivers[rkey]
            if not self.resident_receivers:
                interface.model.to(self.device)
            accum = None
            losses = []
            try:
                for row, samples, rows_cpu in batch_items:
                    sample = samples.get(rkey)
                    if sample is None:
                        continue
                    for attempt in range(2):
                        try:
                            rows_gpu = rows_cpu.to(self.device, non_blocking=True)
                            loss = self._document_loss(row, rkey, sample, rows_gpu)
                            grads = torch.autograd.grad(loss, self.trainable)
                            losses.append(float(loss.detach()))
                            if accum is None:
                                accum = [g.float() for g in grads]
                            else:
                                for a, g in zip(accum, grads):
                                    a.add_(g.float())
                            del rows_gpu, loss, grads
                            break
                        except torch.OutOfMemoryError as error:
                            torch.cuda.empty_cache()
                            if attempt == 0 and self.resident_receivers:
                                # Permanently switch to swapping mode to free ~60 GB VRAM.
                                self.offload_receivers_to_cpu()
                                self.resident_receivers = False
                                oom_fallback = True
                                interface.model.to(self.device)
                                continue
                            skipped.append(f"{rkey}:{row['id']}:{str(error)[:80]}")
                            break
            finally:
                if not self.resident_receivers:
                    interface.model.to("cpu")
                    torch.cuda.empty_cache()
            if accum is not None and losses:
                inv = 1.0 / len(losses)
                per_target_grads[rkey] = [g * inv for g in accum]
                per_target_losses[rkey] = round(sum(losses) / len(losses), 5)

        if not per_target_grads:
            return None
        grads_list = list(per_target_grads.values())
        combined = (training.balanced_gradient(grads_list) if len(grads_list) > 1
                    else grads_list[0])
        norm_val = float(torch.sqrt(sum(g.square().sum() for g in combined)))
        scale = min(1.0, self.clip / max(norm_val, 1e-12))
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
            "grad_norm": round(norm_val, 4), "lr": lr,
            "seconds": round(time.perf_counter() - started, 2),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 1),
            "checks": self.step_checks, "upweighted": self.step_upweighted,
            "resident_receivers": self.resident_receivers,
        }
        if oom_fallback:
            record["oom_fallback"] = True
        if skipped:
            record["skipped"] = skipped
        return record


def evaluate_16k_slice(trainer, rows_16k):
    """Evaluate held-out 12K-16K validation docs across all 4 targets using strict short grading."""
    from speculative_encoding.models import generation_config

    torch = trainer.torch
    extracted = trainer.extract_source_rows(rows_16k)
    if trainer.resident_receivers:
        trainer.load_receivers_to_gpu()
    pairs = []
    for rkey in trainer.targets:
        interface, tokenizer = trainer.receivers[rkey]
        swap = not trainer.resident_receivers
        if swap:
            interface.model.to(trainer.device)
        eos = generation_config(interface.model, 1)["eos_token_ids"]
        try:
            for row, samples, rows_cpu in extracted:
                sample = samples.get(rkey)
                if sample is None:
                    continue
                with torch.no_grad():
                    rows_gpu = rows_cpu.to(trainer.device, non_blocking=True)
                    prepared = trainer.training.prepare(
                        interface, sample, rows_gpu, trainer.device, stage=1)
                    hidden = trainer.training.translate(
                        trainer.translator, train.LOOPED, prepared, interface)
                    cache, _ = interface.write_prefix(
                        prepared.doc_ids, hidden, prepared.header_cache,
                        prepared.doc.target_positions)
                    after = torch.tensor(sample.target.after_ids, device=trainer.device)
                    start = len(prepared.header_ids) + int(prepared.doc_ids.numel())
                    tr_ids = interface.greedy(cache, after, start, max_new_tokens=32,
                                              eos_token_ids=eos)
                    nat_ids = interface.generate(
                        torch.tensor(sample.target.header_ids + sample.target.doc_ids
                                     + sample.target.after_ids, device=trainer.device),
                        max_new_tokens=32, eos_token_ids=eos)
                    del prepared, hidden, cache, rows_gpu
                tr_ok = bool(ev._grade(row, tokenizer.decode(tr_ids, skip_special_tokens=True))["correct"])
                nat_ok = bool(ev._grade(row, tokenizer.decode(nat_ids, skip_special_tokens=True))["correct"])
                pairs.append({"receiver": rkey, "id": row["id"], "native": nat_ok, "translated": tr_ok})
        finally:
            if swap:
                interface.model.to("cpu")
                torch.cuda.empty_cache()
    return {
        "n": len(pairs),
        "native": sum(p["native"] for p in pairs),
        "translated": sum(p["translated"] for p in pairs),
        "lost": sum(p["native"] and not p["translated"] for p in pairs),
        "gained": sum(p["translated"] and not p["native"] for p in pairs),
        "pairs": pairs,
    }


def validation(trainer, held_out, held_out_16k, handle):
    result = trainer.evaluate(held_out, record_pairs=True)
    pairs = result.pop("pairs")
    for is_long in (False, True):
        subset = [p for p in pairs if p["long"] == is_long]
        result["long_counts" if is_long else "short_counts"] = {
            "n": len(subset), "native": sum(p["native"] for p in subset),
            "translated": sum(p["translated"] for p in subset),
            "lost": sum(p["native"] and not p["translated"] for p in subset),
            "gained": sum(p["translated"] and not p["native"] for p in subset),
        }
    if held_out_16k:
        res_16k = evaluate_16k_slice(trainer, held_out_16k)
        pairs_16k = res_16k.pop("pairs")
        result["long16k_counts"] = res_16k
        write_rows(RUN / f"eval16k-pairs-step{trainer.step}.jsonl", pairs_16k)
    write_rows(RUN / f"eval-pairs-step{trainer.step}.jsonl", pairs)
    train._log(handle, result)
    train.runs.commit()


@app.function(image=train.image, gpu="B200", volumes=train.VOLUMES, secrets=train.SECRETS,
              timeout=24 * 3600, memory=262144, scaledown_window=10, max_containers=1)
def run_train(resume: bool = False):
    import torch

    manifest = json.loads((DATA / "manifest.json").read_text())
    if digest(INIT) != manifest["init_sha256"]:
        raise ValueError("Init checkpoint changed since mine")
    for name, expected in manifest["sha256"].items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Unexpected data change: {name}")
    rows = list(read_rows(DATA / "train.jsonl"))
    held_out = list(read_rows(DATA / "eval.jsonl"))
    held_out_16k = list(read_rows(DATA / "eval_long16k.jsonl"))
    if len(rows) != STEPS * BATCH:
        raise ValueError(f"Expected {STEPS * BATCH} train docs, got {len(rows)}")

    config = {
        "name": RUN.name, "stage": 2, "init": str(INIT), "data_dir": str(DATA),
        "targets": list(TARGETS), "steps": STEPS, "lr": LR, "warmup": WARMUP,
        "batch_size": BATCH, "source_chunk": CHUNK, "max_doc_tokens": MAX_DOC,
        "eval_every": INTERVAL, "schedule": SCHEDULE,
        "failure_weight": FAILURE_WEIGHT, "ood_held_out": "race",
        "manifest": manifest,
    }
    if resume:
        if json.loads((RUN / "config.json").read_text()) != config:
            raise ValueError("Resume config mismatch")
    else:
        RUN.mkdir()
        (RUN / "config.json").write_text(json.dumps(config, indent=2))
        train.runs.commit()

    trainer = LongQAV2Trainer(
        TARGETS, stage=2, lr=LR, warmup=WARMUP, steps=STEPS, schedule=SCHEDULE,
        weight_decay=1e-3, clip=1.0,
        init_state=torch.load(INIT, map_location="cpu", weights_only=True),
        max_doc_tokens=MAX_DOC, batch_size=BATCH, source_chunk=CHUNK)
    if resume:
        trainer.resume(RUN)
    params = sum(p.numel() for p in trainer.trainable)
    if params != 86854656 or trainer.docs_seen != trainer.step * BATCH:
        raise ValueError("Unexpected sender parameters or cursor")

    with (RUN / "log.jsonl").open("a") as handle:
        train._log(handle, {"start": True, **config, "gpu": torch.cuda.get_device_name(),
                            "trainable": params, "resumed_at": trainer.step if resume else None})
        train.runs.commit()
        if trainer.step == 0 and not (RUN / "eval-pairs-step0.jsonl").exists():
            validation(trainer, held_out, held_out_16k, handle)
        while trainer.step < STEPS:
            pos = trainer.docs_seen
            count = min(CHUNK, (INTERVAL - trainer.step % INTERVAL) * BATCH, len(rows) - pos)
            t0 = time.perf_counter()
            items = trainer.extract_source_rows(rows[pos:pos + count])
            train._log(handle, {"source_chunk": len(items), "at_step": trainer.step,
                                "source_seconds": round(time.perf_counter() - t0, 2)})
            for i in range(0, len(items), BATCH):
                record = trainer.train_batch(items[i:i + BATCH])
                if not record or not torch.isfinite(torch.tensor(record["grad_norm"])).item():
                    raise RuntimeError(f"Invalid training step: {record}")
                train._log(handle, record)
            del items
            if trainer.step % INTERVAL == 0:
                trainer.save(RUN, snapshot=True)
                validation(trainer, held_out, held_out_16k, handle)
        result = {"done": True, "step": trainer.step, "docs": trainer.docs_seen}
        train._log(handle, result)
    train.runs.commit()
    return result


# ---- Stage 4: Paired 7-peer frozen-suite evaluation (vs H200 step 625 AND vs v1 step 100) ------

@app.function(image=train.image, volumes={"/runs": train.runs}, cpu=0.25, memory=2048,
              timeout=6 * 3600, max_containers=1)
def evaluate(step: int = 200):
    """Evaluate ``source-inkling2-mini-step{step}.pt`` across all 7 peers on the frozen suite,
    reusing H200 step-625 native answers, and report paired diffs vs baseline and vs v1 step 100
    (with 100% OOD RACE broken out cleanly)."""
    state = f"source-inkling2-mini-step{step}.pt"
    suite = reference.DATA / "questions.jsonl"
    report_path = RUN / f"comparison-step{step}.json"
    progress = RUN / f"evaluation-step{step}.json"

    questions = list(read_rows(suite))
    if Counter(q["task"] for q in questions) != ev.RECEIVER_SUITE:
        raise ValueError("Unexpected evaluation task counts")

    base_init = ROOT / reference.BASE / reference.STATE
    fingerprint = {"state": state, "sha256": digest(RUN / state),
                   "suite_sha256": digest(suite), "baseline_sha256": digest(base_init)}
    calls = {}
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["inputs"] != fingerprint:
            raise ValueError("Existing evaluation used different inputs")
        calls = saved["calls"]
    if report_path.exists():
        return json.loads(report_path.read_text())

    def persist(phase):
        progress.write_text(json.dumps({"phase": phase, "inputs": fingerprint,
                                        "calls": calls}, indent=2))
        train.runs.commit()

    def suite_file(run_name, peer, state_file):
        return ev._suite_path(run_name, peer, state_file, str(suite))

    baseline = {peer: list(read_rows(suite_file(reference.BASE, peer, reference.STATE)))
                for peer in reference.PEERS}
    v1_rows = {peer: list(read_rows(suite_file(V1_RUN, peer, V1_STATE)))
               for peer in reference.PEERS
               if suite_file(V1_RUN, peer, V1_STATE).exists()}

    evaluator = ev.suite_receiver.with_options(gpu="H200", max_containers=len(baseline),
                                               scaledown_window=5)
    for peer in baseline:
        out_path = suite_file(RUN.name, peer, state)
        if peer not in calls and not out_path.with_suffix(".json").exists():
            call = evaluator.spawn(RUN.name, peer, state, {}, frozen_suite=str(suite),
                                   native_run=reference.BASE, native_state_file=reference.STATE)
            calls[peer] = call.object_id
            persist("evaluating")
            print(peer, call.object_id, flush=True)
    for peer, call_id in list(calls.items()):
        try:
            modal.FunctionCall.from_id(call_id).get()
        except Exception:
            del calls[peer]
            persist("failed")
            raise
    train.runs.reload()

    cand_rows = {peer: list(read_rows(suite_file(RUN.name, peer, state))) for peer in reference.PEERS}
    vs_base = reference.comparison(questions, {p: (baseline[p], cand_rows[p]) for p in reference.PEERS},
                                   candidate="longqa_v2")
    report = {
        "inputs": fingerprint,
        "ood_task": "race",
        "baseline": reference.BASE,
        "run": RUN.name,
        "step": step,
        "vs_baseline": vs_base,
    }
    if len(v1_rows) == len(reference.PEERS):
        report["vs_v1_step100"] = reference.comparison(
            questions, {p: (v1_rows[p], cand_rows[p]) for p in reference.PEERS},
            candidate="longqa_v2")

    # Explicit OOD RACE + long16k + quality summary across all 7 peers.
    ood_summary = {}
    for task in ("race", "quality", "long16k"):
        vals = [p["tasks"][task]["longqa_v2_retention"]
                for p in vs_base["all_lengths"]["peers"].values()]
        bvals = [p["tasks"][task]["baseline_retention"]
                 for p in vs_base["all_lengths"]["peers"].values()]
        ood_summary[task] = {
            "baseline_macro": round(sum(bvals) / len(bvals), 4),
            "v2_macro": round(sum(vals) / len(vals), 4),
            "delta_pp": round(100 * (sum(vals) - sum(bvals)) / len(vals), 2),
        }
    report["highlight_tasks"] = ood_summary

    report_path.write_text(json.dumps(report, indent=2))
    persist("complete")
    return report


@app.function(image=train.image, volumes={"/runs": train.runs}, timeout=15 * 60, cpu=2, memory=8192)
def export_weights(step: int = 250, name: str = "") -> dict:
    """Export the trained Inkling sender tensors alone, in bf16, in the split format's
    ``source-<model>.pt`` layout with a manifest."""
    import torch

    state_file = f"source-inkling2-mini-step{step}.pt"
    out_name = name or f"inkling2-mini-source-v2-step{step}"
    src_path = RUN / state_file
    saved = torch.load(src_path, map_location="cpu", weights_only=True)
    state = {k: v.to(torch.bfloat16) for k, v in saved.get("source", saved).items()}
    out = RUN / "export"
    out.mkdir(exist_ok=True)
    pt_path = out / f"{out_name}.pt"
    torch.save(state, pt_path)

    eval_summary = None
    cmp_path = RUN / f"comparison-step{step}.json"
    if cmp_path.exists():
        cmp_data = json.loads(cmp_path.read_text())
        eval_summary = {
            "frozen_suite_sha256": cmp_data["inputs"]["suite_sha256"],
            "macro_all_245": round(cmp_data["vs_baseline"]["all_lengths"]["macro"]["longqa_v2_retention"], 4),
            "macro_up_to_8192": round(cmp_data["vs_baseline"]["up_to_8192"]["macro"]["longqa_v2_retention"], 4),
            "delta_vs_base_pp": round(cmp_data["vs_baseline"]["all_lengths"]["macro"]["delta_pp"], 2),
            "highlight_tasks": cmp_data.get("highlight_tasks"),
            "peers": {
                peer: round(p["longqa_v2_retention"], 4)
                for peer, p in cmp_data["vs_baseline"]["all_lengths"]["peers"].items()
            },
        }

    manifest = {
        "model": train.LOOPED,
        "hf_id": "thinkingmachines/Inkling-2-Mini",
        "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        "streams": int(next(v for k, v in state.items() if ".states." in k).shape[0]),
        "translator": "RampPublic/speculative-encoding translator/ (PAPER7_D8_KLONLY_SEED1)",
        "trained_from": {
            "run": RUN.name, "state": state_file, "step": step, "stage": 2,
            "source_sha256": digest(src_path),
        },
        "recipe": (
            "init from ink-s2-longqa-v1 step 100 (from ink-s2-long step 625); 250 steps batch 4 "
            "lr 5e-6 cosine (warmup 15) up to 16384 tokens on offline failure-mined QuALITY + "
            "BoolQ + full 10-para 8K-16K HotpotQA + short anchor (RACE held out 100% OOD); "
            "4 receivers ministral3-8b + qwen3-14b + ministral3-14b + llama31-8b; "
            "shared translator blocks and base models frozen"
        ),
        "parameters": sum(v.numel() for v in state.values()),
        "dtype": "bfloat16",
        "sha256": digest(pt_path),
        "bytes": pt_path.stat().st_size,
        "eval_frozen_245": eval_summary,
        "usage": (
            "checkpoints.add_source(translator, 'inkling2-mini', SourceGeometry(49, 2304)); "
            "checkpoints.load_source_state(translator, 'inkling2-mini', torch.load(path))"
        ),
    }
    (out / f"{out_name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    train.runs.commit()
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "mine", "train", "resume", "evaluate", "export"])
    parser.add_argument("--step", type=int, default=250,
                        help="Checkpoint step to evaluate or export")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing prepared candidate pool (prepare stage only)")
    args = parser.parse_args()
    with app.run(detach=True):
        if args.stage == "prepare":
            job = prepare.spawn(overwrite=args.overwrite)
        elif args.stage == "mine":
            job = mine.spawn()
        elif args.stage in ("train", "resume"):
            job = run_train.spawn(resume=args.stage == "resume")
        elif args.stage == "export":
            job = export_weights.spawn(step=args.step)
        else:
            job = evaluate.spawn(step=args.step)
        print(app.app_id, job.object_id, flush=True)
