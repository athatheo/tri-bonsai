"""Thin wrapper around the Berkeley Function Calling Leaderboard runner.

BFCL ships its own CLI (``bfcl evaluate``) and a Python API where you register
a model class implementing ``generate(prompt, ...) -> str``. We expose the
merged ``mlx_lm`` model under that interface and shell out to BFCL for the
actual scoring — re-implementing BFCL's prompt formatting and AST grader is a
deliberate non-goal.

Usage from the CLI:

.. code-block:: bash

    tri-bonsai eval --model out/merged --suite bfcl_v3 --gorilla-root ~/src/gorilla

The Bonsai-1.7B published BFCL score (used as a comparison baseline) is in the
model card on Hugging Face.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BFCLConfig:
    model_dir: str
    suite: str = "bfcl_v3"
    gorilla_root: str = "~/src/gorilla"
    max_new_tokens: int = 512
    temperature: float = 0.0


class MLXBFCLModel:
    """Adapter exposing the BFCL ``Model`` interface backed by ``mlx_lm``.

    Registered with BFCL via its model-zoo plugin hook; the actual registration
    is environment-specific so we keep this class importable in isolation.
    """

    def __init__(self, model_dir: str, max_new_tokens: int = 512, temperature: float = 0.0):
        from mlx_lm import generate, load

        self._generate = generate
        self.model, self.tokenizer = load(model_dir)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def generate(self, prompt: str, **_: object) -> str:
        return self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=self.max_new_tokens,
            temp=self.temperature,
        )


def run_bfcl(cfg: BFCLConfig) -> Path:
    """Invoke BFCL's evaluator and return the path to the JSON results file."""
    gorilla = Path(cfg.gorilla_root).expanduser()
    bfcl_dir = gorilla / "berkeley-function-call-leaderboard"
    if not bfcl_dir.exists():
        raise FileNotFoundError(
            f"BFCL directory not found at {bfcl_dir}; clone gorilla-llm/gorilla first"
        )
    cmd = [
        "bfcl",
        "evaluate",
        "--model",
        f"tri-bonsai::{cfg.model_dir}",
        "--test-category",
        cfg.suite,
    ]
    subprocess.run(cmd, check=True, cwd=str(bfcl_dir))
    return bfcl_dir / "score" / f"{cfg.suite}.json"
