"""YOLO training and validation helpers. Finished runs are reused from their JSON summary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# The machine has an MLflow tracking URI from another project. Point this process at a
# local sqlite file and a short experiment name so Ultralytics can log without aborting.
os.environ.pop("MLFLOW_REGISTRY_URI", None)
_mlflow_db = (Path(__file__).resolve().parents[1] / "results" / "mlflow.db").as_posix()
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + _mlflow_db
os.environ["MLFLOW_EXPERIMENT_NAME"] = "floorplan-detection"
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("COMET_MODE", "disabled")

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from .paths import CONFIGS, FAST_EPOCHS, FAST_FINAL_EPOCHS, MODELS, RESULTS, ROOT, RUNS, SEED


def log(message: str) -> None:
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "train_log.txt").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_catalog() -> dict:
    return json.loads((RESULTS / "class_catalog.json").read_text(encoding="utf-8"))


def class_names() -> list[str]:
    trainable = load_catalog()["trainable"]
    return [row["name"] for row in sorted(trainable, key=lambda row: row["id"])]


def summary_path(run_name: str) -> Path:
    return RESULTS / "runs" / f"{run_name}.json"


def read_summary(run_name: str) -> dict | None:
    path = summary_path(run_name)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") == "success" and Path(payload["best_pt"]).exists():
        return payload
    return None


def write_summary(payload: dict) -> dict:
    path = summary_path(payload["run_name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _per_class(metrics, names: list[str]) -> list[dict]:
    box = metrics.box
    rows = []
    indexes = list(box.ap_class_index)
    for i, cls in enumerate(indexes):
        cls_id = int(cls)
        rows.append(
            {
                "id": cls_id,
                "name": names[cls_id] if cls_id < len(names) else str(cls_id),
                "precision": float(box.p[i]),
                "recall": float(box.r[i]),
                "ap50": float(box.ap50[i]),
                "ap50_95": float(box.ap[i]),
            }
        )
    return rows


def score_checkpoint(
    weights: Path,
    data_yaml: Path,
    names: list[str],
    split: str = "val",
    imgsz: int = 640,
    batch: int = 8,
    plots: bool = False,
) -> dict:
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        plots=plots,
        project=str(RUNS),
        name="val",
        exist_ok=True,
        verbose=False,
        amp=True,
    )
    per_class = _per_class(metrics, names)
    macro = float(np.mean([row["ap50_95"] for row in per_class])) if per_class else 0.0
    params = int(sum(p.numel() for p in model.model.parameters()))
    return {
        "split": split,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "macro_map50_95": macro,
        "per_class": per_class,
        "params": params,
        "speed": {key: float(value) for key, value in dict(metrics.speed).items()},
    }


def inference_ms(weights: Path, data_yaml: Path, imgsz: int = 640, n_images: int = 30) -> float:
    """Median-free mean milliseconds per image, batch 1, after a short warmup."""
    payload = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    val_path = Path(payload["val"])
    if not val_path.is_absolute():
        val_path = Path(payload.get("path", data_yaml.parent)) / val_path
    if val_path.is_dir():
        images = [
            str(path)
            for path in sorted(val_path.iterdir())
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ][:n_images]
    else:
        images = [line for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()][:n_images]
    if len(images) < 5:
        return float("nan")
    model = YOLO(str(weights))
    for image in images[:3]:
        model.predict(image, imgsz=imgsz, device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    for image in images:
        model.predict(image, imgsz=imgsz, device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0 / len(images)


def _train_in_subprocess(kwargs: dict) -> Path:
    """Train in a new interpreter so a CUDA OOM does not poison the next attempt."""
    jobs = RESULTS / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    job_path = jobs / f"{kwargs['run_name']}.json"
    job_path.write_text(json.dumps(kwargs), encoding="utf-8")
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run(
        [sys.executable, "-m", "src.train_worker", str(job_path)],
        cwd=str(ROOT),
        env=env,
        check=False,
    )
    error_path = job_path.with_suffix(".error")
    result_path = job_path.with_suffix(".result")
    if error_path.exists():
        text = error_path.read_text(encoding="utf-8")
        if "out of memory" in text.lower():
            raise MemoryError(text[-2000:])
        raise RuntimeError(text[-2000:])
    if not result_path.exists():
        raise RuntimeError(f"Training process for {kwargs['run_name']} ended without a checkpoint.")
    return Path(result_path.read_text(encoding="utf-8").strip())


def _cap_validation_batch() -> None:
    """Keep validation at the training batch. Ultralytics otherwise doubles it and that exceeds 4 GB."""
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    if getattr(DetectionTrainer, "_floorplan_capped", False):
        return
    original = DetectionTrainer.get_dataloader

    def capped(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            batch_size = max(1, batch_size // 2)
        return original(self, dataset_path, batch_size=batch_size, rank=rank, mode=mode)

    DetectionTrainer.get_dataloader = capped
    DetectionTrainer._floorplan_capped = True


def _train_once(
    model_source: str,
    data_yaml: Path,
    run_name: str,
    epochs: int,
    batch: int,
    imgsz: int,
    freeze: int,
    lr0: float,
    patience: int,
    pretrained: bool,
    extra: dict | None = None,
    workers: int = 0,
    validate_during: bool = True,
) -> Path:
    _cap_validation_batch()
    RUNS.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_source)
    args = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": 0,
        "workers": workers,
        "amp": True,
        "cache": False,
        "project": str(RUNS),
        "name": run_name,
        "exist_ok": True,
        "pretrained": pretrained,
        "freeze": freeze,
        "lr0": lr0,
        "patience": patience,
        "seed": SEED,
        "deterministic": False,
        "plots": False,
        "verbose": True,
        "close_mosaic": 0,
        "save": True,
        "val": validate_during,
        "resume": False,
    }
    if extra:
        args.update(extra)
    model.train(**args)
    best = RUNS / run_name / "weights" / "best.pt"
    if not best.exists():
        last = RUNS / run_name / "weights" / "last.pt"
        if not last.exists():
            raise RuntimeError(f"No checkpoint written for {run_name}")
        return last
    return best


def train_run(
    run_name: str,
    model_source: str,
    data_yaml: Path,
    epochs: int,
    batch: int = 8,
    imgsz: int = 640,
    freeze: int = 0,
    lr0: float = 0.01,
    patience: int | None = None,
    pretrained: bool = True,
    names: list[str] | None = None,
    score_split: str = "val",
    plots: bool = False,
    extra: dict | None = None,
    workers: int = 0,
    validate_during: bool = True,
    force: bool = False,
) -> dict:
    """Train one detector, retrying with a smaller batch if the GPU runs out of memory."""
    existing = None if force else read_summary(run_name)
    if existing and (
        existing.get("epochs_requested") != epochs or existing.get("imgsz") != imgsz or existing.get("data_yaml") != str(data_yaml)
    ):
        existing = None
    if existing:
        log(f"Reusing finished run {run_name}")
        return existing
    names = names or class_names()
    if patience is None:
        patience = epochs
    notes = [
        "Validation uses the same batch as training. Ultralytics would otherwise double it, which exceeded 4 GB."
    ]
    tried = []
    current_batch = batch
    best = None
    started = time.perf_counter()
    while current_batch >= 1:
        tried.append(current_batch)
        try:
            run_dir = RUNS / run_name
            if run_dir.exists():
                shutil.rmtree(run_dir, ignore_errors=True)
            log(f"Training {run_name} model={model_source} epochs={epochs} batch={current_batch} freeze={freeze} lr0={lr0}")
            best = _train_in_subprocess(
                {
                    "model_source": model_source,
                    "data_yaml": str(data_yaml),
                    "run_name": run_name,
                    "epochs": epochs,
                    "batch": current_batch,
                    "imgsz": imgsz,
                    "freeze": freeze,
                    "lr0": lr0,
                    "patience": patience,
                    "pretrained": pretrained,
                    "extra": extra,
                    "workers": workers,
                    "validate_during": validate_during,
                }
            )
            break
        except MemoryError as exc:
            notes.append(f"Batch {current_batch} ran out of memory.")
            log(notes[-1] + " " + str(exc).splitlines()[-1][:300])
            current_batch //= 2
            if current_batch < 1:
                payload = {
                    "run_name": run_name,
                    "status": "oom",
                    "notes": notes,
                    "model_source": model_source,
                }
                write_summary(payload)
                return payload
    minutes = (time.perf_counter() - started) / 60.0
    assert best is not None
    scored = score_checkpoint(best, data_yaml, names, split=score_split, imgsz=imgsz, batch=min(current_batch, 8), plots=plots)
    try:
        scored["inference_ms"] = inference_ms(best, data_yaml, imgsz=imgsz)
    except Exception as exc:  # timing should not discard a finished training run
        scored["inference_ms"] = None
        notes.append(f"Inference timing failed: {exc}")
    epochs_ran = epochs
    results_csv = RUNS / run_name / "results.csv"
    if results_csv.exists():
        lines = results_csv.read_text(encoding="utf-8").strip().splitlines()
        epochs_ran = max(0, len(lines) - 1)
    payload = {
        "run_name": run_name,
        "status": "success",
        "model_source": model_source,
        "pretrained": pretrained,
        "data_yaml": str(data_yaml),
        "epochs_requested": epochs,
        "epochs_ran": epochs_ran,
        "batch_requested": batch,
        "batch": current_batch,
        "batches_tried": tried,
        "imgsz": imgsz,
        "freeze": freeze,
        "lr0": lr0,
        "patience": patience,
        "minutes": round(minutes, 2),
        "best_pt": str(best),
        "notes": notes,
        **scored,
    }
    log(
        f"Finished {run_name}: mAP50={payload['map50']:.4f} mAP50-95={payload['map50_95']:.4f} "
        f"macro={payload['macro_map50_95']:.4f} in {payload['minutes']} min"
    )
    return write_summary(payload)


def train_two_stage(
    run_name: str,
    model_source: str,
    data_yaml: Path,
    epochs: int = 20,
    batch: int = 8,
    imgsz: int = 640,
    lr0: float = 0.01,
    patience: int | None = None,
    names: list[str] | None = None,
    plots: bool = False,
    force: bool = False,
) -> dict:
    """Freeze the backbone for the first half of the epochs, then train the full network.

    The frozen stage always runs to completion. Early stopping applies only to the
    unfrozen stage, and only when ``patience`` is set.
    """
    existing = None if force else read_summary(run_name)
    if existing:
        log(f"Reusing finished run {run_name}")
        return existing
    first = max(1, epochs // 2)
    second = epochs - first
    if second < 1:
        stage1 = train_run(
            run_name=run_name,
            model_source=model_source,
            data_yaml=data_yaml,
            epochs=first,
            batch=batch,
            imgsz=imgsz,
            freeze=10,
            lr0=lr0,
            patience=first,
            pretrained=True,
            names=names,
            plots=plots,
            force=force,
        )
        if stage1.get("status") == "success":
            stage1 = dict(stage1)
            stage1["freeze"] = "two_stage"
            stage1["notes"] = list(stage1.get("notes") or []) + ["Two-stage request had one epoch, so only the frozen stage ran."]
            return write_summary(stage1)
        return stage1
    stage1 = train_run(
        run_name=f"{run_name}_stage1",
        model_source=model_source,
        data_yaml=data_yaml,
        epochs=first,
        batch=batch,
        imgsz=imgsz,
        freeze=10,
        lr0=lr0,
        patience=first,
        pretrained=True,
        names=names,
        plots=False,
        force=force,
    )
    if stage1.get("status") != "success":
        return stage1
    stage2 = train_run(
        run_name=f"{run_name}_stage2",
        model_source=stage1["best_pt"],
        data_yaml=data_yaml,
        epochs=second,
        batch=batch,
        imgsz=imgsz,
        freeze=0,
        lr0=lr0,
        patience=second if patience is None else patience,
        pretrained=True,
        names=names,
        plots=plots,
        force=force,
    )
    if stage2.get("status") != "success":
        return stage2
    payload = dict(stage2)
    payload["run_name"] = run_name
    payload["model_source"] = model_source
    payload["freeze"] = "two_stage"
    payload["minutes"] = round(stage1["minutes"] + stage2["minutes"], 2)
    payload["epochs_requested"] = epochs
    payload["epochs_ran"] = stage1["epochs_ran"] + stage2["epochs_ran"]
    payload["stage1"] = stage1["run_name"]
    payload["stage2"] = stage2["run_name"]
    payload["notes"] = stage1.get("notes", []) + stage2.get("notes", [])
    return write_summary(payload)


def comparison_specs() -> list[dict]:
    data = CONFIGS / "architecture_subset.yaml"
    return [
        {
            "run_name": "cmp_yolov8n_scratch",
            "model_source": "yolov8n.yaml",
            "pretrained": False,
            "batch": 8,
            "epochs": FAST_EPOCHS,
            "imgsz": 640,
            "data_yaml": data,
        },
        {
            "run_name": "cmp_yolov8n_coco",
            "model_source": "yolov8n.pt",
            "pretrained": True,
            "batch": 8,
            "epochs": FAST_EPOCHS,
            "imgsz": 640,
            "data_yaml": data,
        },
        {
            "run_name": "cmp_yolo11n_coco",
            "model_source": "yolo11n.pt",
            "pretrained": True,
            "batch": 8,
            "epochs": FAST_EPOCHS,
            "imgsz": 640,
            "data_yaml": data,
        },
        {
            "run_name": "cmp_yolov8s_coco",
            "model_source": "yolov8s.pt",
            "pretrained": True,
            "batch": 4,
            "epochs": FAST_EPOCHS,
            "imgsz": 640,
            "data_yaml": data,
        },
        {
            "run_name": "cmp_rtdetr_l_smoke",
            "model_source": "rtdetr-l.pt",
            "pretrained": True,
            "batch": 1,
            "epochs": FAST_EPOCHS,
            "imgsz": 320,
            "data_yaml": data,
            "eligible": False,
        },
    ]


def run_comparison(force: bool = False) -> list[dict]:
    from .data import write_fast_configs

    write_fast_configs()
    rows = []
    for spec in comparison_specs():
        payload = train_run(
            run_name=spec["run_name"],
            model_source=spec["model_source"],
            data_yaml=spec["data_yaml"],
            epochs=spec["epochs"],
            batch=spec["batch"],
            imgsz=spec["imgsz"],
            pretrained=spec["pretrained"],
            patience=spec["epochs"],
            plots=spec["run_name"] != "cmp_rtdetr_l_smoke",
            force=force,
        )
        payload["eligible_for_final"] = spec.get("eligible", True) and payload.get("status") == "success"
        rows.append(payload)
    _write_table("comparison_table.json", rows)
    return rows


def better_nano(rows: list[dict] | None = None) -> dict:
    rows = rows or [json.loads(path.read_text(encoding="utf-8")) for path in (RESULTS / "runs").glob("cmp_*.json")]
    nanos = [
        row
        for row in rows
        if row.get("status") == "success" and row["run_name"] in {"cmp_yolov8n_scratch", "cmp_yolov8n_coco", "cmp_yolo11n_coco"}
    ]
    if not nanos:
        raise RuntimeError("No finished nano comparison run.")
    return max(nanos, key=lambda row: row["macro_map50_95"])


def _nano_source(winner: dict) -> tuple[str, bool]:
    if winner["pretrained"]:
        return winner["model_source"], True
    return "yolov8n.yaml", False


def run_finetune(force: bool = False) -> list[dict]:
    """Fine-tuning ablations on the better nano model and the 250-plan subset.

    The full-network default learning rate is the comparison run of that nano model.
    It is not trained a second time.
    """
    winner = better_nano()
    source, pretrained = _nano_source(winner)
    data = CONFIGS / "architecture_subset.yaml"
    baseline = dict(winner)
    baseline["alias"] = "ft_full_default_lr"
    baseline["setting"] = "full_default_lr"
    rows = [baseline]
    rows.append(
        train_run(
            run_name="ft_frozen_backbone",
            model_source=source,
            data_yaml=data,
            epochs=FAST_EPOCHS,
            batch=8,
            freeze=10,
            lr0=0.01,
            patience=20,
            pretrained=pretrained,
            force=force,
        )
    )
    rows[-1]["setting"] = "frozen_backbone"
    rows.append(
        train_two_stage(
            run_name="ft_two_stage",
            model_source=source,
            data_yaml=data,
            epochs=max(2, FAST_EPOCHS),
            batch=8,
            lr0=0.01,
            force=force,
        )
    )
    rows[-1]["setting"] = "two_stage"
    rows.append(
        train_run(
            run_name="ft_low_lr",
            model_source=source,
            data_yaml=data,
            epochs=FAST_EPOCHS,
            batch=8,
            freeze=0,
            lr0=1e-4,
            patience=20,
            pretrained=pretrained,
            force=force,
        )
    )
    rows[-1]["setting"] = "low_lr"
    _write_table("finetune_table.json", rows)
    return rows


def best_finetune(rows: list[dict] | None = None) -> dict:
    """Pick the fine-tune setting by macro mAP. The baseline is the better nano comparison run."""
    if rows is None:
        baseline = dict(better_nano())
        baseline["setting"] = "full_default_lr"
        rows = [baseline]
        for name in ("ft_frozen_backbone", "ft_two_stage", "ft_low_lr"):
            payload = read_summary(name)
            if payload:
                rows.append(payload)
    ok = [row for row in rows if row.get("status") == "success"]
    if not ok:
        raise RuntimeError("No fine-tuning run is available.")
    return max(ok, key=lambda row: row["macro_map50_95"])


def run_balance(force: bool = False) -> list[dict]:
    """Apply the better fine-tune setting to the unrebalanced, oversampled, and capped lists."""
    recipe = best_finetune()
    nano = better_nano()
    source = nano["model_source"] if recipe["run_name"] != "ft_two_stage" else nano["model_source"]
    pretrained = bool(nano["pretrained"])
    if not pretrained:
        source = "yolov8n.yaml"
    rows = []
    # Unrebalanced baseline is the winning fine-tune run itself.
    baseline = dict(recipe)
    baseline["balance"] = "none"
    rows.append(baseline)
    for mode in ("oversample", "oversample_cap"):
        data = CONFIGS / f"architecture_subset_{mode}.yaml"
        run_name = f"bal_{mode}"
        if recipe["run_name"] == "ft_two_stage" or recipe.get("freeze") == "two_stage":
            payload = train_two_stage(
                run_name=run_name,
                model_source=source,
                data_yaml=data,
                epochs=max(2, FAST_EPOCHS),
                batch=8,
                lr0=float(recipe.get("lr0", 0.01)),
                force=force,
            )
        else:
            payload = train_run(
                run_name=run_name,
                model_source=source,
                data_yaml=data,
                epochs=FAST_EPOCHS,
                batch=8,
                freeze=int(recipe.get("freeze") or 0),
                lr0=float(recipe.get("lr0", 0.01)),
                patience=20,
                pretrained=pretrained,
                force=force,
            )
        payload["balance"] = mode
        rows.append(payload)
    _write_table("balance_table.json", rows)
    return rows


def best_balance(rows: list[dict] | None = None) -> dict:
    if rows is None:
        rows = json.loads((RESULTS / "balance_table.json").read_text(encoding="utf-8"))
    ok = [row for row in rows if row.get("status") == "success"]
    if not ok:
        raise RuntimeError("No balance run succeeded.")
    return max(ok, key=lambda row: row["macro_map50_95"])


def best_architecture(rows: list[dict] | None = None) -> dict:
    if rows is None:
        rows = json.loads((RESULTS / "comparison_table.json").read_text(encoding="utf-8"))
    ok = [row for row in rows if row.get("status") == "success" and row.get("eligible_for_final", row["run_name"] != "cmp_rtdetr_l_smoke")]
    ok = [row for row in ok if row["run_name"] != "cmp_rtdetr_l_smoke"]
    if not ok:
        raise RuntimeError("No eligible comparison model.")
    return max(ok, key=lambda row: row["macro_map50_95"])


def _write_table(filename: str, rows: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / filename).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    # A flat CSV is easier to paste into the thesis.
    csv_path = RESULTS / filename.replace(".json", ".csv")
    header = ["run_name", "status", "map50", "map50_95", "macro_map50_95", "precision", "recall", "minutes", "batch", "params", "inference_ms"]
    lines = [",".join(header)]
    for row in rows:
        lines.append(
            ",".join(
                str(row.get(key, ""))
                for key in header
            )
        )
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_best(weights: Path, dest_stem: str) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    dest_pt = MODELS / f"{dest_stem}.pt"
    shutil.copy2(weights, dest_pt)
    result = {"pt": str(dest_pt)}
    result_path = RESULTS / "jobs" / f"export_{dest_stem}.result"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)
    completed = subprocess.run(
        [sys.executable, "-m", "src.export_worker", str(dest_pt), str(result_path)],
        cwd=str(ROOT),
        check=False,
    )
    if completed.returncode == 0 and result_path.exists():
        exported = Path(result_path.read_text(encoding="utf-8").strip())
        dest_onnx = MODELS / f"{dest_stem}.onnx"
        if exported.resolve() != dest_onnx.resolve():
            shutil.copy2(exported, dest_onnx)
        result["onnx"] = str(dest_onnx)
    else:
        result["onnx_error"] = f"ONNX export process exited with code {completed.returncode}."
        log(f"ONNX export failed for {dest_stem}: {result['onnx_error']}")
    return result


def prepare_final_lists() -> dict:
    """Rebuild the full training list with the winning balance rule."""
    from .data import build_balanced_list, write_dataset_yaml, write_fast_configs, write_list
    from .paths import SPLITS

    write_fast_configs()
    catalog = load_catalog()
    balance = best_balance()
    mode = balance.get("balance", "none")
    names = [row["name"] for row in catalog["trainable"]]
    rare_ids = {row["id"] for row in catalog["trainable"] if row["name"] in set(catalog["rare_oversample_names"])}
    train_images = [Path(line) for line in (SPLITS / "fast_train.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if mode == "none":
        yaml_path = CONFIGS / "architecture.yaml"
        info = {"mode": "none", "images_out": len(train_images)}
    else:
        balanced, info = build_balanced_list(train_images, rare_ids, mode)
        list_path = SPLITS / f"train_{mode}.txt"
        write_list(list_path, balanced)
        yaml_path = CONFIGS / f"architecture_full_{mode}.yaml"
        write_dataset_yaml(yaml_path, list_path, SPLITS / "fast_val.txt", SPLITS / "fast_test.txt", names)
    (RESULTS / "final_balance.json").write_text(json.dumps({"mode": mode, "info": info, "yaml": str(yaml_path)}, indent=2), encoding="utf-8")
    return {"mode": mode, "yaml": yaml_path, "info": info}


def run_final_architecture(force: bool = False) -> dict:
    arch = best_architecture()
    recipe = best_finetune()
    prepared = prepare_final_lists()
    data = Path(prepared["yaml"])
    source = arch["model_source"]
    pretrained = bool(arch["pretrained"])
    batch = 4 if "yolov8s" in source else 8
    common = {
        "data_yaml": data,
        "batch": batch,
        "imgsz": 640,
        "names": class_names(),
        "force": force,
        "plots": True,
    }
    freeze_value = recipe.get("freeze", 0)
    low_lr = recipe["run_name"] == "ft_low_lr"
    lr0 = 1e-4 if low_lr else float(recipe.get("lr0", 0.01) or 0.01)
    if recipe["run_name"] == "ft_two_stage" or freeze_value == "two_stage":
        payload = train_two_stage(
            run_name="final_architecture",
            model_source=source,
            epochs=max(2, FAST_FINAL_EPOCHS),
            lr0=lr0,
            patience=max(2, FAST_FINAL_EPOCHS),
            **common,
        )
    else:
        freeze = 10 if recipe["run_name"] == "ft_frozen_backbone" or freeze_value == 10 else 0
        payload = train_run(
            run_name="final_architecture",
            model_source=source,
            epochs=FAST_FINAL_EPOCHS,
            freeze=freeze,
            lr0=lr0,
            patience=FAST_FINAL_EPOCHS,
            pretrained=pretrained,
            **common,
        )
    if payload.get("status") != "success":
        return payload
    test_scores = score_checkpoint(Path(payload["best_pt"]), data, class_names(), split="test", plots=True)
    payload["test"] = test_scores
    payload["balance_mode"] = prepared["mode"]
    payload["architecture_choice"] = arch["run_name"]
    payload["finetune_choice"] = recipe["run_name"]
    write_summary(payload)
    exported = export_best(Path(payload["best_pt"]), "architecture_best")
    payload["export"] = exported
    write_summary(payload)
    _write_table("final_architecture.json", [payload])
    return payload


def run_floor500(force: bool = False) -> list[dict]:
    data = CONFIGS / "floor500.yaml"
    names = ["door", "window", "zone"]
    specs = [
        ("floor_yolov8n_scratch", "yolov8n.yaml", False, 8),
        ("floor_yolov8n_coco", "yolov8n.pt", True, 8),
        ("floor_yolo11n_coco", "yolo11n.pt", True, 8),
    ]
    rows = []
    for run_name, source, pretrained, batch in specs:
        rows.append(
            train_run(
                run_name=run_name,
                model_source=source,
                data_yaml=data,
                epochs=FAST_EPOCHS,
                batch=batch,
                patience=FAST_EPOCHS,
                pretrained=pretrained,
                names=names,
                plots=True,
                force=force,
            )
        )
    _write_table("floor500_table.json", rows)
    return rows


def best_floor500(rows: list[dict] | None = None) -> dict:
    if rows is None:
        rows = json.loads((RESULTS / "floor500_table.json").read_text(encoding="utf-8"))
    ok = [row for row in rows if row.get("status") == "success"]
    if not ok:
        raise RuntimeError("No Floor500 run succeeded.")
    return max(ok, key=lambda row: row["map50_95"])
