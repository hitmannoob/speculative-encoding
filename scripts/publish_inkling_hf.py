"""Export Inkling 2 Mini receiver weights (bf16) and publish bidirectional Inkling 2 Mini
translator adapters (sender v2-step250 + receiver recv-s2-step1000) to a private Hugging Face
model repo using Modal's ``huggingface-secret``.

    uvx --with modal python -m scripts.publish_inkling_hf
    uvx --with modal python -m scripts.publish_inkling_hf --repo <org>/speculative-encoding-inkling2-mini
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import modal

from scripts import train_inkling as train

app = modal.App("speculative-encoding-publish-hf")
ROOT = Path("/runs")
SOURCE_EXPORT_PT = ROOT / "ink-s2-longqa-v2/export/inkling2-mini-source-v2-step250.pt"
SOURCE_EXPORT_JSON = ROOT / "ink-s2-longqa-v2/export/inkling2-mini-source-v2-step250.json"
TARGET_SRC = ROOT / "recv-s2/latest.pt"
TARGET_EXPORT_DIR = ROOT / "recv-s2/export"
TARGET_EXPORT_PT = TARGET_EXPORT_DIR / "inkling2-mini-target-recv-s2-step1000.pt"
TARGET_EXPORT_JSON = TARGET_EXPORT_DIR / "inkling2-mini-target-recv-s2-step1000.json"

MODEL_CARD = """---
tags:
  - speculative-encoding
  - kv-cache-translation
  - inkling-2-mini
  - pytorch
library_name: speculative-encoding
---

# Inkling 2 Mini Bidirectional Adapters for Speculative Encoding

Trained source (86.9M params, bf16) and target (171.7M params, bf16) adapters allowing
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
to join the frozen [`RampPublic/speculative-encoding`](https://huggingface.co/RampPublic/speculative-encoding)
unified translator (`PAPER7_D8_KLONLY_SEED1`) in both directions without retraining any
shared translator blocks, peer heads, or base models.

## Files

- `source-inkling2-mini.pt` + `source-inkling2-mini.json`: Inkling as **sender** (`longqa-v2 step 250`, bf16, `SourceGeometry(49, 2304)`).
- `target-inkling2-mini.pt` + `target-inkling2-mini.json`: Inkling as **receiver** (`recv-s2 step 1000`, bf16, `TargetGeometry(96, 2304)`).
- `manifest.json`: machine-readable geometry, SHA-256 digests, and evaluation summary.

## Measured 14 / 14 Retention (Paired, Strict Grading, 245-Question Frozen Suite)

| Peer | **Inkling → Peer (Sender `v2-250`)** | **Peer → Inkling (Receiver `recv-s2`)** | **Sender `long32k` (`n=25`)** |
|---|---:|---:|---:|
| Ministral 3 8B | **99.0%** | **98.0%** | 111.8% (`19/17`) |
| Ministral 3 14B | **96.6%** | **97.0%** | 105.6% (`19/18`) |
| Qwen3.5 9B *(unseen hybrid)* | **96.4%** | **99.0%** | 81.0% (`17/21`) |
| Qwen3 14B | **95.4%** | **99.0%** | 84.2% (`16/19`) |
| Llama 3.1 8B | **91.2%** | **96.3%** | 93.8% (`15/16`) |
| Gemma 4 12B *(unseen hybrid)* | **90.1%** | **96.3%** | 94.4% (`17/18`) |
| Gemma 3 12B *(unseen hybrid)* | **88.5%** | **94.4%** | 100.0% (`17/17`) |
| **7-peer average** | **93.9%** *(+2.6pp vs base, `p<1e-8`)* | **97.0%** *(6/7 indistinguishable)* | **95.8%** *(95.2% pooled, `p=0.36`)* |

- `long16k` pooled retention: **95.9%** (`96.6%` macro, `4W / 0L`).
- 100% OOD `RACE` pooled retention: **89.7%** (`+2.6pp`, `9W / 1L`, `p = 0.022`).
- vLLM NVFP4/MXFP8 sender parity on `Qwen3 14B`: **45/46 (97.8%)** hit agreement, 0 vLLM regressions.

## Usage

```python
import torch
from huggingface_hub import hf_hub_download
from speculative_encoding import checkpoints
from speculative_encoding.translator.model import SourceGeometry, TargetGeometry

# Load base translator for a peer (e.g. qwen3-14b)
found = checkpoints.resolve("qwen3-14b", "qwen3-14b")
translator = checkpoints.load_checkpoint(found.checkpoint, sources=["qwen3-14b"], targets=["qwen3-14b"])

# Attach Inkling as sender
src_path = hf_hub_download("<repo_id>", "source-inkling2-mini.pt")
checkpoints.add_source(translator, "inkling2-mini", SourceGeometry(49, 2304))
checkpoints.load_source_state(translator, "inkling2-mini", torch.load(src_path, map_location="cpu", weights_only=True))

# Attach Inkling as receiver
tgt_path = hf_hub_download("<repo_id>", "target-inkling2-mini.pt")
checkpoints.add_target(translator, "inkling2-mini", TargetGeometry(96, 2304))
checkpoints.load_target_state(translator, "inkling2-mini", torch.load(tgt_path, map_location="cpu", weights_only=True))
```
"""


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(image=train.image, volumes={"/runs": train.runs}, secrets=train.SECRETS,
              timeout=30 * 60, cpu=4, memory=16384)
def publish(repo_id: str = "", private: bool = True) -> dict:
    import torch
    from huggingface_hub import HfApi

    if not private:
        raise ValueError("Refusing to publish non-private repo unless explicitly changed")
    if not SOURCE_EXPORT_PT.exists() or not SOURCE_EXPORT_JSON.exists():
        raise FileNotFoundError(f"Missing exported sender weights: {SOURCE_EXPORT_PT}")
    if not TARGET_SRC.exists():
        raise FileNotFoundError(f"Missing receiver checkpoint: {TARGET_SRC}")

    # 1. Export recv-s2 target head to bf16 (if not already exported).
    saved_tgt = torch.load(TARGET_SRC, map_location="cpu", weights_only=False)
    tgt_step = int(saved_tgt.get("step", 1000))
    tgt_state = {k: v.to(torch.bfloat16) for k, v in saved_tgt.get("target", saved_tgt).items()}
    TARGET_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(tgt_state, TARGET_EXPORT_PT)
    tgt_manifest = {
        "model": train.LOOPED,
        "role": "target",
        "hf_id": "thinkingmachines/Inkling-2-Mini",
        "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        "target_streams": 96,
        "width": 2304,
        "translator": "RampPublic/speculative-encoding translator/ (PAPER7_D8_KLONLY_SEED1)",
        "trained_from": {
            "run": "recv-s2",
            "state": TARGET_SRC.name,
            "step": tgt_step,
            "stage": int(saved_tgt.get("stage", 2)),
        },
        "recipe": (
            "stage 1 (cache fit) 3000 steps; stage 2 (KL distillation) 1000 steps from frozen "
            "senders qwen3-14b + ministral3-8b; shared translator blocks and base models frozen"
        ),
        "parameters": sum(v.numel() for v in tgt_state.values()),
        "dtype": "bfloat16",
        "sha256": _sha256(TARGET_EXPORT_PT),
        "bytes": TARGET_EXPORT_PT.stat().st_size,
        "eval_receiver_suite_245": {
            "macro_7_peers": 0.970,
            "peers": {
                "qwen3-14b": 0.99,
                "ministral3-8b": 0.98,
                "qwen35-9b": 0.99,
                "ministral3-14b": 0.97,
                "llama31-8b": 0.963,
                "gemma4-12b": 0.963,
                "gemma3-12b": 0.944,
            },
        },
        "usage": (
            "checkpoints.add_target(translator, 'inkling2-mini', TargetGeometry(96, 2304)); "
            "checkpoints.load_target_state(translator, 'inkling2-mini', torch.load(path))"
        ),
    }
    TARGET_EXPORT_JSON.write_text(json.dumps(tgt_manifest, indent=2) + "\n")
    train.runs.commit()

    src_manifest = json.loads(SOURCE_EXPORT_JSON.read_text())

    # 2. Authenticate via Modal's huggingface-secret (HF_TOKEN env var).
    api = HfApi()
    whoami = api.whoami()
    namespace = whoami["name"]
    target_repo = repo_id or f"{namespace}/speculative-encoding-inkling2-mini"

    api.create_repo(target_repo, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(target_repo)
    if not info.private:
        raise RuntimeError(f"Safety abort: {target_repo} is NOT private!")

    top_manifest = {
        "base_translator_repo": "RampPublic/speculative-encoding",
        "base_translator_folder": "translator",
        "model": train.LOOPED,
        "hf_id": "thinkingmachines/Inkling-2-Mini",
        "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        "files": {
            "source": {
                "path": "source-inkling2-mini.pt",
                "manifest": "source-inkling2-mini.json",
                "streams": 49,
                "width": 2304,
                "parameters": src_manifest["parameters"],
                "dtype": "bfloat16",
                "sha256": src_manifest["sha256"],
                "bytes": src_manifest["bytes"],
            },
            "target": {
                "path": "target-inkling2-mini.pt",
                "manifest": "target-inkling2-mini.json",
                "streams": 96,
                "width": 2304,
                "parameters": tgt_manifest["parameters"],
                "dtype": "bfloat16",
                "sha256": tgt_manifest["sha256"],
                "bytes": tgt_manifest["bytes"],
            },
        },
    }

    with tempfile.TemporaryDirectory() as staging:
        stage = Path(staging)
        shutil.copyfile(SOURCE_EXPORT_PT, stage / "source-inkling2-mini.pt")
        shutil.copyfile(SOURCE_EXPORT_JSON, stage / "source-inkling2-mini.json")
        shutil.copyfile(TARGET_EXPORT_PT, stage / "target-inkling2-mini.pt")
        shutil.copyfile(TARGET_EXPORT_JSON, stage / "target-inkling2-mini.json")
        (stage / "manifest.json").write_text(json.dumps(top_manifest, indent=2) + "\n")
        (stage / "README.md").write_text(MODEL_CARD.replace("<repo_id>", target_repo))

        commit = api.upload_folder(
            repo_id=target_repo,
            repo_type="model",
            folder_path=str(stage),
            commit_message="Upload Inkling 2 Mini bidirectional adapters (source v2-step250 + target recv-s2-step1000, bf16)",
        )

    final_info = api.model_info(target_repo)
    return {
        "repo_id": target_repo,
        "url": f"https://huggingface.co/{target_repo}",
        "private": bool(final_info.private),
        "commit_oid": getattr(commit, "oid", None) or final_info.sha,
        "source": top_manifest["files"]["source"],
        "target": top_manifest["files"]["target"],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="", help="Optional target HF repo_id (default: <whoami>/speculative-encoding-inkling2-mini)")
    args = parser.parse_args()
    with app.run():
        res = publish.remote(repo_id=args.repo, private=True)
        print(json.dumps(res, indent=2), flush=True)
