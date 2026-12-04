"""Train the chosen detectors on the full splits.

Architecture: YOLOv8n from COCO, 15 epochs with the backbone frozen, then up to
50 epochs unfrozen (stops after 20 epochs without improvement).
Floor500: YOLOv8n from COCO, up to 100 epochs, same early stop.
Finished weights are copied into the desktop app. The previous app files, if
any, are kept next to them with a _short suffix.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from src.paths import CONFIGS, ROOT, RUNS
from src.train import _cap_validation_batch, log, train_run

APP_WEIGHTS = ROOT.parent / "Project" / "assets" / "weights"
FLOOR500 = CONFIGS / "floor500_full.yaml"


def _publish(best_pt: str, target_name: str) -> None:
    APP_WEIGHTS.mkdir(parents=True, exist_ok=True)
    target = APP_WEIGHTS / target_name
    if target.exists():
        backup = target.with_name(target.stem + "_short" + target.suffix)
        if not backup.exists():
            shutil.copy2(target, backup)
            log(f"Kept the previous app weights at {backup}")
    shutil.copy2(best_pt, target)
    log(f"Copied {best_pt} to {target}")


def _stage2_epochs_done() -> int:
    csv_path = RUNS / "full_architecture_stage2" / "results.csv"
    if not csv_path.exists():
        return 0
    lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def _resume_stage2() -> Path:
    """Continue the interrupted unfrozen run. train_run() would delete its folder."""
    from ultralytics import YOLO

    last = RUNS / "full_architecture_stage2" / "weights" / "last.pt"
    best = RUNS / "full_architecture_stage2" / "weights" / "best.pt"
    done = _stage2_epochs_done()
    if done >= 50:
        log(f"full_architecture_stage2 already has {done} epochs")
        return best
    _cap_validation_batch()
    log(f"Resuming full_architecture_stage2 from epoch {done} of 50")
    model = YOLO(str(last))
    model.train(resume=True)
    del model
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best


def main() -> None:
    log("Continuing full-data training: finish architecture stage 2, then floor500 up to 100")
    architecture_best = _resume_stage2()
    _publish(str(architecture_best), "architecture_best.pt")
    floor = train_run(
        run_name="full_floor500",
        model_source="yolov8n.pt",
        data_yaml=FLOOR500,
        epochs=100,
        batch=8,
        imgsz=640,
        freeze=0,
        lr0=0.01,
        patience=20,
        pretrained=True,
        names=["door", "window", "zone"],
        plots=False,
    )
    if floor.get("status") != "success":
        raise SystemExit(f"floor500 failed: {floor.get('status')}")
    _publish(floor["best_pt"], "floor500_best.pt")
    log("Full-data training finished")


if __name__ == "__main__":
    main()
