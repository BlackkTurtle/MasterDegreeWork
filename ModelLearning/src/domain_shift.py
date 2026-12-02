"""CAD-to-sketch transfer: Architecture door/window predictions on Floor500."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

from .data import imread, read_label_rows
from .paths import CONFIGS, FIGURES, FLOOR500, RESULTS
from .train import best_floor500, load_catalog, log


def _xywhn_to_xyxy(x: float, y: float, w: float, h: float, width: int, height: int) -> np.ndarray:
    return np.array(
        [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height],
        dtype=np.float32,
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changing = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]))


def ap50(gt: dict[str, list[np.ndarray]], preds: list[tuple[str, float, np.ndarray]], iou_thr: float = 0.5) -> float | None:
    npos = sum(len(boxes) for boxes in gt.values())
    if npos == 0:
        return None
    ordered = sorted(preds, key=lambda row: row[1], reverse=True)
    taken = {image: np.zeros(len(boxes), dtype=bool) for image, boxes in gt.items()}
    tp = np.zeros(len(ordered))
    fp = np.zeros(len(ordered))
    for i, (image, _conf, box) in enumerate(ordered):
        boxes = gt.get(image, [])
        if not boxes:
            fp[i] = 1
            continue
        ious = [_iou(box, other) for other in boxes]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not taken[image][j]:
            taken[image][j] = True
            tp[i] = 1
        else:
            fp[i] = 1
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / npos
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    return _average_precision(recall, precision)


def _test_images() -> list[Path]:
    payload = yaml.safe_load((CONFIGS / "floor500.yaml").read_text(encoding="utf-8"))
    test = Path(payload["test"])
    if not test.is_absolute():
        test = Path(payload.get("path", FLOOR500)) / test
    if test.is_file():
        return [Path(line) for line in test.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(test.glob("*.jpg"))


def _collect(model: YOLO, images: list[Path], class_map: dict[int, str], conf: float = 0.001) -> dict[str, dict]:
    """Return gt and preds for the names this model is asked to score.

    class_map maps a predicted class id to a shared name ('door' or 'window').
    Ground truth is read from Floor500 labels: 0 door, 1 window, 2 zone.
    """
    gt_names = ["door", "window", "zone"]
    wanted = sorted(set(class_map.values()))
    gt = {name: {} for name in wanted}
    preds = {name: [] for name in wanted}
    for image_path in images:
        image = imread(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        key = image_path.stem
        label_path = FLOOR500 / "test" / "labels" / f"{image_path.stem}.txt"
        for cls, x, y, w, h in read_label_rows(label_path):
            if cls >= len(gt_names):
                continue
            name = gt_names[cls]
            if name not in gt:
                continue
            gt[name].setdefault(key, []).append(_xywhn_to_xyxy(x, y, w, h, width, height))
        result = model.predict(str(image_path), conf=conf, iou=0.7, imgsz=640, device=0, verbose=False)[0]
        if result.boxes is None:
            continue
        for xyxy, score, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            name = class_map.get(int(cls))
            if name is None:
                continue
            preds[name].append((key, float(score), xyxy.astype(np.float32)))
    for name in wanted:
        for key in list(gt[name]):
            if key not in gt[name]:
                continue
        # Images with no ground-truth boxes still need an entry so false positives are counted.
        for image_path in images:
            gt[name].setdefault(image_path.stem, [])
    return {"gt": gt, "preds": preds}


def _score_maps(bundle: dict) -> dict[str, float | None]:
    scores = {}
    for name, gt in bundle["gt"].items():
        scores[name] = ap50(gt, bundle["preds"][name])
    door = scores.get("door")
    window = scores.get("window")
    if door is not None and window is not None:
        scores["door_window_map50"] = (door + window) / 2
    return scores


def run_domain_shift() -> dict:
    catalog = load_catalog()
    names = {row["name"]: row["id"] for row in catalog["trainable"]}
    arch_weights = Path(json.loads((RESULTS / "final_architecture.json").read_text(encoding="utf-8"))[0]["best_pt"])
    floor_row = best_floor500()
    images = _test_images()
    log(f"Domain shift on {len(images)} Floor500 test images")
    arch_model = YOLO(str(arch_weights))
    floor_model = YOLO(floor_row["best_pt"])
    arch_bundle = _collect(
        arch_model,
        images,
        {names["single door"]: "door", names["window"]: "window"},
    )
    floor_bundle = _collect(
        floor_model,
        images,
        {0: "door", 1: "window", 2: "zone"},
    )
    report = {
        "n_test_images": len(images),
        "architecture_model": str(arch_weights),
        "floor500_model": floor_row["best_pt"],
        "floor500_run": floor_row["run_name"],
        "cad_on_floor500": _score_maps(arch_bundle),
        "floor500_on_floor500": _score_maps(floor_bundle),
        "note": (
            "Both scores use the same all-point AP at IoU 0.5 on the Floor500 test images. "
            "The CAD model contributes only single-door and window boxes. Zone has no CAD class."
        ),
    }
    cad = report["cad_on_floor500"]["door_window_map50"]
    native = report["floor500_on_floor500"]["door_window_map50"]
    report["drop"] = None if cad is None or native is None else float(native - cad)
    (RESULTS / "domain_shift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot(report)
    log(f"Domain shift door+window AP50 CAD={cad} Floor500={native} drop={report['drop']}")
    return report


def _plot(report: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    labels = ["door", "window"]
    cad = [report["cad_on_floor500"].get(name) or 0 for name in labels]
    native = [report["floor500_on_floor500"].get(name) or 0 for name in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.18, native, width=0.36, label="Floor500 model", color="#2a9d8f")
    ax.bar(x + 0.18, cad, width=0.36, label="CAD model", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AP50")
    ax.set_title("Hand-drawn Floor500 test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "domain_shift.png", dpi=120)
    plt.close(fig)


def main() -> None:
    run_domain_shift()


if __name__ == "__main__":
    main()
