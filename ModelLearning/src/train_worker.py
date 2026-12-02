"""Train one YOLO run in a clean process."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def main() -> None:
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    error_path = job_path.with_suffix(".error")
    result_path = job_path.with_suffix(".result")
    error_path.unlink(missing_ok=True)
    result_path.unlink(missing_ok=True)
    try:
        from src.train import _train_once

        best = _train_once(
            model_source=job["model_source"],
            data_yaml=Path(job["data_yaml"]),
            run_name=job["run_name"],
            epochs=int(job["epochs"]),
            batch=int(job["batch"]),
            imgsz=int(job["imgsz"]),
            freeze=int(job["freeze"]) if not isinstance(job["freeze"], str) else job["freeze"],
            lr0=float(job["lr0"]),
            patience=int(job["patience"]),
            pretrained=bool(job["pretrained"]),
            extra=job.get("extra"),
            workers=int(job.get("workers", 2)),
            validate_during=bool(job.get("validate_during", True)),
        )
        result_path.write_text(str(best), encoding="utf-8")
    except Exception:
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit(1)
