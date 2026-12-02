"""Execute the training notebooks in order. Finished runs are reused."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "notebooks/02_model_comparison.ipynb",
    "notebooks/03_finetune_and_balance.ipynb",
    "notebooks/04_train_final_models.ipynb",
    "notebooks/05_personalized_corrections.ipynb",
]


def main() -> None:
    log_path = ROOT / "results" / "notebook_runner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    notebooks = sys.argv[1:] or NOTEBOOKS
    for notebook in notebooks:
        stamp = datetime.now().isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} START {notebook}\n")
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=86400",
                "--ExecutePreprocessor.kernel_name=python312",
                str(ROOT / notebook),
            ],
            cwd=ROOT,
        )
        stamp = datetime.now().isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} END {notebook} code={completed.returncode}\n")
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
