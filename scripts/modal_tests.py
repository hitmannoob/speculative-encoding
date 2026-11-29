"""Run the CPU test suite on Modal (nothing installed or downloaded locally).

    modal run scripts/modal_tests.py                                   # every test
    modal run scripts/modal_tests.py --args "tests/test_looped_target.py -s"
"""

from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
app = modal.App("speculative-encoding-tests")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.11.0", "transformers==5.24.1", "huggingface-hub", "numpy",
                    "safetensors", "accelerate", "tiktoken", "tokenizers", "pytest",
                    extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "speculative_encoding", "/repo/speculative_encoding")
    .add_local_dir(HERE / "tests", "/repo/tests")
    .add_local_dir(HERE / "examples", "/repo/examples")
)
hf_cache = modal.Volume.from_name("speculative-encoding-hf-cache", create_if_missing=True)


@app.function(image=image, volumes={"/hf": hf_cache}, cpu=8, memory=16384, timeout=30 * 60)
def run_tests(args: str = "tests -q") -> int:
    import subprocess

    result = subprocess.run(["python", "-m", "pytest", *args.split()], cwd="/repo",
                            env={"PYTHONPATH": "/repo", "HF_HOME": "/hf", "PATH": "/usr/local/bin:/usr/bin:/bin"})
    hf_cache.commit()
    return result.returncode


@app.local_entrypoint()
def main(args: str = "tests -q"):
    code = run_tests.remote(args)
    print(f"pytest exit code {code}")
