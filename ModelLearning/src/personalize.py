"""Simulated user corrections: replay fine-tuning versus a prototype override."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO

from .data import imread, label_path_for, read_label_rows
from .domain_shift import _iou, _xywhn_to_xyxy
from .paths import CONFIGS, FIGURES, RESULTS, SEED
from .train import class_names, load_catalog, log, score_checkpoint, train_run

CURVE = (10, 30, 60)
TUNE_COUNT = 20
EPOCHS = 1
REPLAY_PER_IMAGE = 5


def _vector_from_embed(value) -> np.ndarray | None:
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return _vector_from_embed(value[-1])
    if not torch.is_tensor(value):
        return None
    tensor = value.detach().float()
    if tensor.ndim == 4:
        tensor = tensor.mean(dim=(2, 3))
    elif tensor.ndim == 3:
        tensor = tensor.mean(dim=1)
    tensor = tensor.reshape(1, -1)
    tensor = F.normalize(tensor, dim=1)
    return tensor.cpu().numpy()[0]


def crop_feature(model: YOLO, image: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1 = max(0, int(xyxy[0]))
    y1 = max(0, int(xyxy[1]))
    x2 = min(width, int(xyxy[2]))
    y2 = min(height, int(xyxy[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = image[y1:y2, x1:x2]
    # Layer 9 is the SPPF output on both YOLOv8 and YOLO11.
    embedded = model.embed(crop, embed=[9], verbose=False)
    return _vector_from_embed(embedded)


def collect_corrections(weights: Path, limit_pool: int = 120) -> list[dict]:
    """High-confidence class mistakes on the Architecture test plans.

    A correction is a ground-truth box whose best overlapping prediction has the wrong class.
    Missed boxes are not corrections: the app action is changing a detected class.
    """
    catalog = load_catalog()
    names = [row["name"] for row in catalog["trainable"]]
    test_list = Path(yaml.safe_load((CONFIGS / "architecture.yaml").read_text(encoding="utf-8"))["test"])
    images = [Path(line) for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = YOLO(str(weights))
    found = []
    log(f"Scanning {len(images)} test images for class mistakes")
    for image_path in images:
        image = imread(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        gt_rows = read_label_rows(label_path_for(image_path))
        if not gt_rows:
            continue
        result = model.predict(str(image_path), conf=0.25, iou=0.5, imgsz=640, device=0, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        pred_xyxy = result.boxes.xyxy.cpu().numpy()
        pred_cls = result.boxes.cls.cpu().numpy().astype(int)
        pred_conf = result.boxes.conf.cpu().numpy()
        for cls, x, y, w, h in gt_rows:
            gt_box = _xywhn_to_xyxy(x, y, w, h, width, height)
            ious = [_iou(gt_box, other) for other in pred_xyxy]
            j = int(np.argmax(ious))
            if ious[j] < 0.5 or int(pred_cls[j]) == cls:
                continue
            found.append(
                {
                    "image": str(image_path),
                    "cls": int(cls),
                    "name": names[int(cls)],
                    "xywh": [float(x), float(y), float(w), float(h)],
                    "pred_cls": int(pred_cls[j]),
                    "pred_name": names[int(pred_cls[j])] if int(pred_cls[j]) < len(names) else str(int(pred_cls[j])),
                    "conf": float(pred_conf[j]),
                }
            )
    found.sort(key=lambda row: row["conf"], reverse=True)
    # Keep the mistakes a user is most likely to see, with a cap per true class.
    kept = []
    per_class: dict[int, int] = defaultdict(int)
    for row in found:
        if per_class[row["cls"]] >= 15:
            continue
        kept.append(row)
        per_class[row["cls"]] += 1
        if len(kept) >= limit_pool:
            break
    log(f"Class mistakes: {len(found)}; pool used: {len(kept)}")
    return kept


def split_pool(pool: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(SEED)
    order = np.arange(len(pool))
    rng.shuffle(order)
    shuffled = [pool[int(i)] for i in order]
    tune_n = min(TUNE_COUNT, max(1, len(shuffled) // 4))
    tune = shuffled[:tune_n]
    curve = shuffled[tune_n:]
    return curve, tune


def _link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _write_correction_dataset(corrections: list[dict], replay: bool, root: Path) -> Path:
    if root.exists():
        shutil.rmtree(root)
    image_dir = root / "images"
    label_dir = root / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    by_image: dict[str, list[dict]] = defaultdict(list)
    for row in corrections:
        by_image[row["image"]].append(row)
    for image, rows in by_image.items():
        src = Path(image)
        _link_or_copy(src, image_dir / src.name)
        lines = [f"{row['cls']} {row['xywh'][0]:.6f} {row['xywh'][1]:.6f} {row['xywh'][2]:.6f} {row['xywh'][3]:.6f}" for row in rows]
        (label_dir / f"{src.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if replay:
        train_list = Path(yaml.safe_load((CONFIGS / "architecture.yaml").read_text(encoding="utf-8"))["train"])
        pool = [Path(line) for line in train_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng = np.random.default_rng(SEED)
        rng.shuffle(pool)
        need = REPLAY_PER_IMAGE * len(by_image)
        added = 0
        for src in pool:
            if src.name in {Path(image).name for image in by_image}:
                continue
            _link_or_copy(src, image_dir / src.name)
            label = label_path_for(src)
            text = label.read_text(encoding="utf-8") if label.exists() else ""
            (label_dir / f"{src.stem}.txt").write_text(text, encoding="utf-8")
            added += 1
            if added >= need:
                break
    names = class_names()
    yaml_path = root / "data.yaml"
    # Point Ultralytics at the folder. Val stays the official untouched split.
    official = yaml.safe_load((CONFIGS / "architecture.yaml").read_text(encoding="utf-8"))
    payload = {
        "path": str(root.resolve()),
        "train": "images",
        "val": official["val"],
        "names": {i: name for i, name in enumerate(names)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def _match_fix(model: YOLO, corrections: list[dict]) -> float:
    if not corrections:
        return float("nan")
    by_image: dict[str, list[dict]] = defaultdict(list)
    for row in corrections:
        by_image[row["image"]].append(row)
    fixed = 0
    total = 0
    for image, rows in by_image.items():
        picture = imread(Path(image))
        if picture is None:
            total += len(rows)
            continue
        height, width = picture.shape[:2]
        result = model.predict(image, conf=0.25, iou=0.5, imgsz=640, device=0, verbose=False)[0]
        pred_xyxy = np.zeros((0, 4))
        pred_cls = np.zeros((0,), dtype=int)
        if result.boxes is not None and len(result.boxes):
            pred_xyxy = result.boxes.xyxy.cpu().numpy()
            pred_cls = result.boxes.cls.cpu().numpy().astype(int)
        for row in rows:
            total += 1
            x, y, w, h = row["xywh"]
            gt_box = _xywhn_to_xyxy(x, y, w, h, width, height)
            if len(pred_xyxy) == 0:
                continue
            ious = [_iou(gt_box, other) for other in pred_xyxy]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and int(pred_cls[j]) == int(row["cls"]):
                fixed += 1
    return fixed / total if total else float("nan")


def _prototypes(model: YOLO, corrections: list[dict]) -> dict[int, np.ndarray]:
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    for row in corrections:
        image = imread(Path(row["image"]))
        if image is None:
            continue
        height, width = image.shape[:2]
        x, y, w, h = row["xywh"]
        feature = crop_feature(model, image, _xywhn_to_xyxy(x, y, w, h, width, height))
        if feature is not None:
            grouped[int(row["cls"])].append(feature)
    centers = {}
    for cls, vectors in grouped.items():
        mean = np.mean(np.stack(vectors), axis=0)
        norm = np.linalg.norm(mean)
        if norm > 0:
            centers[cls] = mean / norm
    return centers


def _predict_classes(model: YOLO, image_path: str, centers: dict[int, np.ndarray], threshold: float) -> tuple[np.ndarray, np.ndarray]:
    image = imread(Path(image_path))
    result = model.predict(image_path, conf=0.25, iou=0.5, imgsz=640, device=0, verbose=False)[0]
    if image is None or result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    classes = result.boxes.cls.cpu().numpy().astype(int).copy()
    xyxy = result.boxes.xyxy.cpu().numpy()
    if not centers:
        return xyxy, classes
    ids = sorted(centers)
    matrix = np.stack([centers[i] for i in ids])
    for index, box in enumerate(xyxy):
        feature = crop_feature(model, image, box)
        if feature is None:
            continue
        sims = matrix @ feature
        j = int(np.argmax(sims))
        if float(sims[j]) >= threshold:
            classes[index] = ids[j]
    return xyxy, classes


def _prototype_fix(model: YOLO, corrections: list[dict], centers: dict[int, np.ndarray], threshold: float) -> float:
    if not corrections:
        return float("nan")
    by_image: dict[str, list[dict]] = defaultdict(list)
    for row in corrections:
        by_image[row["image"]].append(row)
    fixed = 0
    total = 0
    for image, rows in by_image.items():
        picture = imread(Path(image))
        if picture is None:
            total += len(rows)
            continue
        height, width = picture.shape[:2]
        pred_xyxy, pred_cls = _predict_classes(model, image, centers, threshold)
        for row in rows:
            total += 1
            x, y, w, h = row["xywh"]
            gt_box = _xywhn_to_xyxy(x, y, w, h, width, height)
            if len(pred_xyxy) == 0:
                continue
            ious = [_iou(gt_box, other) for other in pred_xyxy]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and int(pred_cls[j]) == int(row["cls"]):
                fixed += 1
    return fixed / total if total else float("nan")


def _tune_threshold(model: YOLO, centers: dict[int, np.ndarray], tune_rows: list[dict]) -> float:
    best_thr = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.3, 0.9, 13):
        score = _prototype_fix(model, tune_rows, centers, float(threshold))
        if score > best_score:
            best_score = score
            best_thr = float(threshold)
    return best_thr


def _fewshot_extra() -> dict:
    return {
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.1,
        "fliplr": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "erasing": 0.0,
        "close_mosaic": 0,
        "workers": 0,
    }


def run_personalization(force: bool = False) -> dict:
    out_path = RESULTS / "personalization.json"
    if out_path.exists() and not force:
        log("Reusing personalization report")
        return json.loads(out_path.read_text(encoding="utf-8"))
    final_path = RESULTS / "final_architecture.json"
    weights = Path(json.loads(final_path.read_text(encoding="utf-8"))[0]["best_pt"])
    base = YOLO(str(weights))
    pool = collect_corrections(weights)
    curve, tune = split_pool(pool)
    ks = [k for k in CURVE if k <= len(curve)]
    if not ks and curve:
        ks = [len(curve)]
    base_map = score_checkpoint(weights, CONFIGS / "architecture.yaml", class_names(), split="val", plots=False)
    report = {
        "weights": str(weights),
        "pool": len(pool),
        "curve_available": len(curve),
        "tune": len(tune),
        "base_val_map50": base_map["map50"],
        "base_val_map50_95": base_map["map50_95"],
        "base_val_macro": base_map["macro_map50_95"],
        "runs": [],
        "protocol": (
            "Corrections are high-confidence wrong classes on the test plans. "
            "Each fine-tune label contains only the corrected box. "
            "Replay adds five original training images per corrected image. "
            "The backbone stays frozen for 1 epoch at lr 1e-4. "
            "Prototype features are the pooled SPPF embedding of the corrected crop. "
            "The cosine threshold is chosen on a held-out tune set. "
            "Validation mAP is the untouched Architecture validation split."
        ),
    }
    root = RESULTS / "personalization"
    root.mkdir(parents=True, exist_ok=True)
    (root / "pool.json").write_text(json.dumps({"curve": curve, "tune": tune}, indent=2), encoding="utf-8")
    for k in ks:
        subset = curve[:k]
        for replay in (False, True):
            tag = f"k{k}_{'replay' if replay else 'noreplay'}"
            data_yaml = _write_correction_dataset(subset, replay, root / tag)
            n_images = len(list((root / tag / "images").glob("*.png")))
            trained = train_run(
                run_name=f"pers_{tag}",
                model_source=str(weights),
                data_yaml=data_yaml,
                epochs=EPOCHS,
                batch=min(8, max(1, n_images)),
                freeze=10,
                lr0=1e-4,
                patience=EPOCHS,
                pretrained=True,
                workers=0,
                validate_during=False,
                extra=_fewshot_extra(),
                force=force,
            )
            model = YOLO(trained["best_pt"])
            row = {
                "method": "finetune_replay" if replay else "finetune",
                "k": k,
                "images": n_images,
                "fix_rate_corrected": _match_fix(model, subset),
                "fix_rate_tune": _match_fix(model, tune),
                "val_map50": trained["map50"],
                "val_map50_95": trained["map50_95"],
                "val_macro": trained["macro_map50_95"],
                "minutes": trained["minutes"],
                "best_pt": trained["best_pt"],
            }
            report["runs"].append(row)
            log(f"{tag} fix={row['fix_rate_corrected']:.3f} val mAP50-95={row['val_map50_95']:.3f}")
        centers = _prototypes(base, subset)
        threshold = _tune_threshold(base, centers, tune) if centers else 0.5
        report["runs"].append(
            {
                "method": "prototype",
                "k": k,
                "images": len({row["image"] for row in subset}),
                "threshold": threshold,
                "n_prototypes": len(centers),
                "fix_rate_corrected": _prototype_fix(base, subset, centers, threshold),
                "fix_rate_tune": _prototype_fix(base, tune, centers, threshold),
                "val_map50": base_map["map50"],
                "val_map50_95": base_map["map50_95"],
                "val_macro": base_map["macro_map50_95"],
                "minutes": 0.0,
                "note": "Base weights are unchanged, so validation mAP cannot move.",
            }
        )
    base_fix = _match_fix(base, curve[: ks[-1]] if ks else [])
    report["base_fix_rate_on_curve"] = base_fix
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot(report)
    return report


def _plot(report: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, color in (("finetune", "#e76f51"), ("finetune_replay", "#2a9d8f"), ("prototype", "#264653")):
        rows = [row for row in report["runs"] if row["method"] == method]
        if not rows:
            continue
        xs = [row["k"] for row in rows]
        axes[0].plot(xs, [row["fix_rate_corrected"] for row in rows], marker="o", color=color, label=method)
        axes[1].plot(xs, [row["val_map50_95"] for row in rows], marker="o", color=color, label=method)
    axes[0].set_title("Fix rate on corrected objects")
    axes[1].set_title("Validation mAP50-95")
    axes[0].set_xlabel("Corrections")
    axes[1].set_xlabel("Corrections")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "personalization.png", dpi=120)
    plt.close(fig)


def main() -> None:
    run_personalization()


if __name__ == "__main__":
    main()
