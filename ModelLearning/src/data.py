"""Audit Architecture and Floor500, then build a leakage-free 12-class split."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .paths import (
    ARCH_IMAGES,
    ARCH_LABELS,
    ARCH_YAML,
    CONFIGS,
    EMPTY_FRACTION,
    FAST_FLOOR_TEST,
    FAST_FLOOR_TRAIN,
    FAST_FLOOR_VAL,
    FAST_TEST_IMAGES,
    FAST_TRAIN_IMAGES,
    FAST_VAL_IMAGES,
    FIGURES,
    FLOOR500,
    MAX_REPEAT,
    MIN_BOXES,
    MODELNET,
    PREPARED,
    PREPARED_IMAGES,
    PREPARED_LABELS,
    RARE_NAMES,
    RESULTS,
    SEED,
    SPLITS,
    SUBSET_PLANS,
)


def imread(path: Path) -> np.ndarray | None:
    """Read an image whose path may contain non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    buf.tofile(str(path))


def load_original_names() -> list[str]:
    payload = yaml.safe_load(ARCH_YAML.read_text(encoding="utf-8"))
    names = payload["names"]
    if not isinstance(names, list) or len(names) != 28:
        raise RuntimeError(f"Expected 28 class names in {ARCH_YAML}, found {names!r}")
    return [str(name) for name in names]


def read_label_rows(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    rows: list[tuple[int, float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = (float(v) for v in parts[1:5])
        if w <= 0 or h <= 0:
            continue
        rows.append((cls, x, y, w, h))
    return rows


def plan_id(stem: str) -> str:
    return stem.split("-", 1)[0]


def count_architecture(names: list[str]) -> dict:
    box_counts: Counter[int] = Counter()
    images_per_class: Counter[int] = Counter()
    plan_boxes: dict[str, Counter[int]] = defaultdict(Counter)
    plan_images: Counter[str] = Counter()
    empty = 0
    n_images = 0
    areas_by_class: dict[int, list[float]] = defaultdict(list)
    for label_path in ARCH_LABELS.glob("*.txt"):
        n_images += 1
        pid = plan_id(label_path.stem)
        plan_images[pid] += 1
        rows = read_label_rows(label_path)
        if not rows:
            empty += 1
            continue
        seen: set[int] = set()
        for cls, _x, _y, w, h in rows:
            box_counts[cls] += 1
            plan_boxes[pid][cls] += 1
            areas_by_class[cls].append(float(w * h))
            seen.add(cls)
        for cls in seen:
            images_per_class[cls] += 1
    return {
        "n_images": n_images,
        "n_plans": len(plan_images),
        "empty_images": empty,
        "box_counts": box_counts,
        "images_per_class": images_per_class,
        "plan_boxes": plan_boxes,
        "plan_images": plan_images,
        "areas_by_class": areas_by_class,
        "names": names,
    }


def trainable_from_counts(names: list[str], box_counts: Counter[int]) -> tuple[list[dict], list[dict], list[dict]]:
    trainable: list[dict] = []
    rare: list[dict] = []
    empty: list[dict] = []
    new_id = 0
    for original_id, name in enumerate(names):
        boxes = int(box_counts.get(original_id, 0))
        record = {"original_id": original_id, "name": name, "boxes": boxes}
        if boxes >= MIN_BOXES:
            record["id"] = new_id
            trainable.append(record)
            new_id += 1
        elif boxes == 0:
            empty.append(record)
        else:
            rare.append(record)
    return trainable, rare, empty


def _split_boxes(split: set[str], plan_boxes: dict[str, Counter[int]], cls: int) -> int:
    return sum(plan_boxes[plan].get(cls, 0) for plan in split)


def _train_still_covers(train: set[str], donor: str, plan_boxes: dict[str, Counter[int]], class_ids: list[int]) -> bool:
    for cls in class_ids:
        if _split_boxes(train - {donor}, plan_boxes, cls) <= 0:
            return False
    return True


def _can_leave_split(split: set[str], plan: str, plan_boxes: dict[str, Counter[int]], class_ids: list[int]) -> bool:
    """True when removing this plan does not wipe a class that the split currently has."""
    for cls in class_ids:
        if _split_boxes(split, plan_boxes, cls) > 0 and _split_boxes(split - {plan}, plan_boxes, cls) <= 0:
            return False
    return True


def assign_plan_splits(plan_boxes: dict[str, Counter[int]], class_ids: list[int]) -> tuple[list[str], list[str], list[str], list[str]]:
    """80/10/10 split of plan ids. Tiles from one plan stay together.

    Every trainable class must appear in train, val, and test. Classes with fewer
    than 200 boxes also need several validation and test boxes, otherwise one box
    would dominate that class's AP.
    """
    plans = sorted(plan_boxes)
    rng = np.random.default_rng(SEED)
    order = plans.copy()
    rng.shuffle(order)
    n = len(order)
    n_train = int(round(0.8 * n))
    n_val = int(round(0.1 * n))
    train = set(order[:n_train])
    val = set(order[n_train : n_train + n_val])
    test = set(order[n_train + n_val :])
    notes: list[str] = []
    all_plans = train | val | test

    def target(cls: int) -> int:
        total = _split_boxes(all_plans, plan_boxes, cls)
        if total >= 200:
            return 1
        return max(1, min(5, total // 10))

    for split_name, split in (("val", val), ("test", test)):
        for cls in class_ids:
            guard = 0
            while _split_boxes(split, plan_boxes, cls) < target(cls):
                guard += 1
                if guard > 30:
                    notes.append(
                        f"{split_name} class {cls} has {_split_boxes(split, plan_boxes, cls)} boxes; "
                        f"could not reach {target(cls)}."
                    )
                    break
                donors = [plan for plan in train if plan_boxes[plan].get(cls, 0) > 0]
                donors.sort(key=lambda plan: plan_boxes[plan].get(cls, 0), reverse=True)
                moved = False
                for donor in donors:
                    if not _train_still_covers(train, donor, plan_boxes, class_ids):
                        continue
                    if _split_boxes(train - {donor}, plan_boxes, cls) < target(cls):
                        continue
                    recipients = [plan for plan in split if _can_leave_split(split, plan, plan_boxes, class_ids)]
                    recipients = [plan for plan in recipients if plan_boxes[plan].get(cls, 0) == 0] or recipients
                    if not recipients:
                        continue
                    recipients.sort(key=lambda plan: (plan_boxes[plan].get(cls, 0), sum(plan_boxes[plan].values())))
                    recip = recipients[0]
                    train.remove(donor)
                    split.remove(recip)
                    train.add(recip)
                    split.add(donor)
                    notes.append(
                        f"Moved plan {donor} into {split_name} for class {cls} "
                        f"({plan_boxes[donor].get(cls, 0)} boxes), swapping out {recip}."
                    )
                    moved = True
                    break
                if not moved:
                    notes.append(f"Stopped moving class {cls} into {split_name} at {_split_boxes(split, plan_boxes, cls)} boxes.")
                    break
    for split_name, split in (("train", train), ("val", val), ("test", test)):
        missing = [cls for cls in class_ids if _split_boxes(split, plan_boxes, cls) <= 0]
        if missing:
            raise RuntimeError(f"{split_name} is missing classes {missing}")
    return sorted(train), sorted(val), sorted(test), notes


def choose_subset(train_plans: list[str], plan_boxes: dict[str, Counter[int]], rare_ids: list[int]) -> list[str]:
    """250 training plans, forcing every rare class to appear."""
    rng = np.random.default_rng(SEED)
    selected: list[str] = []
    selected_set: set[str] = set()
    for cls in rare_ids:
        holders = [plan for plan in train_plans if plan_boxes[plan].get(cls, 0) > 0]
        rng.shuffle(holders)
        have = sum(plan_boxes[plan].get(cls, 0) for plan in selected)
        for plan in holders:
            if have > 0 and len(selected) >= SUBSET_PLANS:
                break
            if plan in selected_set:
                have += 0
                continue
            if have > 0:
                break
            selected.append(plan)
            selected_set.add(plan)
            have += plan_boxes[plan].get(cls, 0)
    rest = [plan for plan in train_plans if plan not in selected_set]
    rng.shuffle(rest)
    for plan in rest:
        if len(selected) >= SUBSET_PLANS:
            break
        selected.append(plan)
    if len(selected) < SUBSET_PLANS:
        raise RuntimeError(f"Only {len(selected)} train plans are available for the subset.")
    return sorted(selected)


def remap_rows(
    rows: list[tuple[int, float, float, float, float]],
    id_map: dict[int, int],
) -> list[tuple[int, float, float, float, float]]:
    kept = []
    for cls, x, y, w, h in rows:
        if cls not in id_map:
            continue
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        h = min(max(h, 0.0), 1.0)
        if w <= 0 or h <= 0:
            continue
        kept.append((id_map[cls], x, y, w, h))
    return kept


def ensure_image_junction() -> None:
    PREPARED.mkdir(parents=True, exist_ok=True)
    if PREPARED_IMAGES.exists():
        return
    subprocess.check_call(["cmd", "/c", "mklink", "/J", str(PREPARED_IMAGES), str(ARCH_IMAGES)])


def write_remapped_labels(id_map: dict[int, int]) -> dict[str, int]:
    PREPARED_LABELS.mkdir(parents=True, exist_ok=True)
    written = 0
    empty = 0
    for label_path in ARCH_LABELS.glob("*.txt"):
        rows = remap_rows(read_label_rows(label_path), id_map)
        dest = PREPARED_LABELS / label_path.name
        if rows:
            text = "\n".join(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for cls, x, y, w, h in rows) + "\n"
        else:
            text = ""
            empty += 1
        dest.write_text(text, encoding="utf-8")
        written += 1
    return {"labels_written": written, "empty_after_remap": empty}


def images_for_plans(plans: set[str] | list[str]) -> list[Path]:
    wanted = set(plans)
    # Keep the junction path. Path.resolve() would follow it into data/Architecture
    # and Ultralytics would then read the original 28-class labels.
    paths = [PREPARED_IMAGES / path.name for path in PREPARED_IMAGES.glob("*.png") if plan_id(path.stem) in wanted]
    return sorted(paths)


def write_list(path: Path, images: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(Path(image).absolute()) for image in images]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataset_yaml(path: Path, train_list: Path, val_list: Path, test_list: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(PREPARED.resolve()),
        "train": str(train_list.resolve()),
        "val": str(val_list.resolve()),
        "test": str(test_list.resolve()),
        "names": {i: name for i, name in enumerate(names)},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def label_path_for(image: Path) -> Path:
    """Same replacement Ultralytics uses: the images folder becomes the labels folder.

    absolute() is used instead of resolve() so a directory junction is not followed.
    """
    text = str(Path(image).absolute())
    needle = f"{os.sep}images{os.sep}"
    if needle not in text:
        raise RuntimeError(f"Image path has no images folder: {text}")
    replaced = f"{os.sep}labels{os.sep}".join(text.rsplit(needle, 1))
    return Path(replaced).with_suffix(".txt")


def class_ids_in_list(images: list[Path]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for image in images:
        for cls, *_rest in read_label_rows(label_path_for(image)):
            counts[cls] += 1
    return counts


def build_balanced_list(images: list[Path], rare_ids: set[int], mode: str) -> tuple[list[Path], dict]:
    """Repeat images that contain rare classes. Optionally cap empty tiles at 10%."""
    if mode not in {"none", "oversample", "oversample_cap"}:
        raise ValueError(mode)
    records = []
    box_counts: Counter[int] = Counter()
    image_counts: Counter[int] = Counter()
    for image in images:
        classes = [cls for cls, *_rest in read_label_rows(label_path_for(image))]
        records.append({"image": image, "classes": classes, "empty": len(classes) == 0})
        for cls in set(classes):
            image_counts[cls] += 1
        for cls in classes:
            box_counts[cls] += 1
    if mode == "none":
        info = {
            "mode": mode,
            "images_in": len(images),
            "images_out": len(images),
            "empty_in": sum(record["empty"] for record in records),
            "empty_out": sum(record["empty"] for record in records),
            "box_counts_before": {str(k): int(v) for k, v in sorted(box_counts.items())},
            "box_counts_after": {str(k): int(v) for k, v in sorted(box_counts.items())},
        }
        return list(images), info

    frequent = [cls for cls, count in box_counts.items() if count >= 500 and cls not in rare_ids]
    if not frequent:
        frequent = [cls for cls in box_counts if cls not in rare_ids]
    target_images = int(np.median([image_counts[cls] for cls in frequent])) if frequent else 1
    repeats = []
    for record in records:
        rare_here = [cls for cls in set(record["classes"]) if cls in rare_ids]
        need = 1
        for cls in rare_here:
            count = image_counts[cls]
            if count:
                need = max(need, int(np.ceil(target_images / count)))
        repeats.append(int(min(MAX_REPEAT, max(1, need))))

    expanded: list[Path] = []
    empty_flags: list[bool] = []
    after_boxes: Counter[int] = Counter()
    for record, repeat in zip(records, repeats):
        for _ in range(repeat):
            expanded.append(record["image"])
            empty_flags.append(record["empty"])
            for cls in record["classes"]:
                after_boxes[cls] += 1

    empty_out = sum(empty_flags)
    if mode == "oversample_cap":
        rng = np.random.default_rng(SEED)
        keep_idx = [i for i, empty in enumerate(empty_flags) if not empty]
        empty_idx = [i for i, empty in enumerate(empty_flags) if empty]
        max_empty = int(len(keep_idx) * EMPTY_FRACTION / (1.0 - EMPTY_FRACTION))
        if len(empty_idx) > max_empty:
            chosen = set(rng.choice(empty_idx, size=max_empty, replace=False).tolist())
        else:
            chosen = set(empty_idx)
        final_idx = keep_idx + sorted(chosen)
        rng.shuffle(final_idx)
        expanded = [expanded[i] for i in final_idx]
        empty_out = len(chosen)
        after_boxes = Counter()
        for image in expanded:
            for cls, *_rest in read_label_rows(label_path_for(image)):
                after_boxes[cls] += 1

    info = {
        "mode": mode,
        "target_images_per_frequent_class": target_images,
        "max_repeat": MAX_REPEAT,
        "empty_fraction_cap": EMPTY_FRACTION if mode == "oversample_cap" else None,
        "images_in": len(images),
        "images_out": len(expanded),
        "empty_in": sum(record["empty"] for record in records),
        "empty_out": int(empty_out),
        "repeat_histogram": dict(Counter(str(value) for value in repeats)),
        "box_counts_before": {str(k): int(v) for k, v in sorted(box_counts.items())},
        "box_counts_after": {str(k): int(v) for k, v in sorted(after_boxes.items())},
    }
    return expanded, info


def _draw_boxes(image: np.ndarray, rows: list[tuple[int, float, float, float, float]], title: str) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for cls, x, y, w, h in rows:
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(canvas, str(cls), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _contact_sheet(tiles: list[np.ndarray], columns: int = 4) -> np.ndarray:
    if not tiles:
        raise RuntimeError("No tiles to draw.")
    height = max(tile.shape[0] for tile in tiles)
    width = max(tile.shape[1] for tile in tiles)
    rows = int(np.ceil(len(tiles) / columns))
    sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        resized = cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA)
        r, c = divmod(index, columns)
        sheet[r * height : (r + 1) * height, c * width : (c + 1) * width] = resized
    return sheet


def save_audit_figures(names: list[str], stats: dict, trainable: list[dict]) -> dict[str, str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    counts = [int(stats["box_counts"].get(i, 0)) for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#2a9d8f" if count >= MIN_BOXES else "#e9c46a" if count else "#e76f51" for count in counts]
    ax.bar(range(len(names)), counts, color=colors)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=75, ha="right", fontsize=8)
    ax.set_ylabel("Boxes (symlog)")
    ax.set_title("Architecture box counts. Teal classes have at least 30 boxes.")
    fig.tight_layout()
    hist_path = FIGURES / "class_histogram.png"
    fig.savefig(hist_path, dpi=120)
    plt.close(fig)

    per_plan = list(stats["plan_images"].values())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(per_plan, bins=30, color="#264653")
    ax.set_xlabel("Tiles per plan")
    ax.set_ylabel("Plans")
    ax.set_title("Tiles sharing a plan id must stay in one split")
    fig.tight_layout()
    plan_path = FIGURES / "tiles_per_plan.png"
    fig.savefig(plan_path, dpi=120)
    plt.close(fig)

    wanted = {record["original_id"]: record["name"] for record in trainable}
    bed_id = names.index("bed")
    chair_id = names.index("chair")
    wanted_examples = dict(wanted)
    found: dict[int, tuple[Path, list]] = {}
    bed_samples: list[tuple[Path, list]] = []
    chair_samples: list[tuple[Path, list]] = []
    for label_path in ARCH_LABELS.glob("*.txt"):
        rows = read_label_rows(label_path)
        if not rows:
            continue
        by_class: dict[int, list] = defaultdict(list)
        for row in rows:
            by_class[row[0]].append(row)
        for cls, cls_rows in by_class.items():
            area = cls_rows[0][3] * cls_rows[0][4]
            if cls in wanted_examples and cls not in found:
                found[cls] = (label_path, cls_rows)
            elif cls in wanted_examples and not (0.002 <= found[cls][1][0][3] * found[cls][1][0][4] <= 0.45) and 0.002 <= area <= 0.45:
                found[cls] = (label_path, cls_rows)
            if cls == bed_id and len(bed_samples) < 4:
                bed_samples.append((label_path, cls_rows))
            if cls == chair_id and len(chair_samples) < 4:
                chair_samples.append((label_path, cls_rows))
        if len(found) == len(wanted_examples) and len(bed_samples) == 4 and len(chair_samples) == 4:
            break

    saved = {"class_histogram": str(hist_path), "tiles_per_plan": str(plan_path)}

    def tiles_from(pairs: list[tuple[Path, list]], title_fn) -> list[np.ndarray]:
        tiles = []
        for label_path, rows in pairs:
            image = imread(ARCH_IMAGES / f"{label_path.stem}.png")
            if image is None:
                continue
            tiles.append(_draw_boxes(image, rows, title_fn(label_path)))
        return tiles

    example_tiles = []
    for record in trainable:
        pair = found.get(record["original_id"])
        if pair is None:
            continue
        label_path, rows = pair
        image = imread(ARCH_IMAGES / f"{label_path.stem}.png")
        if image is not None:
            example_tiles.append(_draw_boxes(image, rows, record["name"]))
    if example_tiles:
        examples = FIGURES / "trainable_examples.png"
        imwrite(examples, _contact_sheet(example_tiles, columns=4))
        saved["trainable_examples"] = str(examples)
    for class_name, samples in (("bed", bed_samples), ("chair", chair_samples)):
        drawn = tiles_from(samples, lambda path, class_name=class_name: f"{class_name} {path.stem}")
        if drawn:
            path = FIGURES / f"original_{class_name}_samples.png"
            imwrite(path, _contact_sheet(drawn, columns=2))
            saved[f"original_{class_name}"] = str(path)
    return saved


def audit_floor500() -> dict:
    summary = {}
    sources: dict[str, set[str]] = {}
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        label_dir = FLOOR500 / folder / "labels"
        counts: Counter[int] = Counter()
        n_images = 0
        empty = 0
        ids: set[str] = set()
        for label_path in label_dir.glob("*.txt"):
            n_images += 1
            ids.add(label_path.name.split("_png")[0])
            rows = read_label_rows(label_path)
            if not rows:
                empty += 1
            for cls, *_rest in rows:
                counts[cls] += 1
        sources[split] = ids
        summary[split] = {
            "images": n_images,
            "empty": empty,
            "sources": len(ids),
            "boxes": {"door": int(counts[0]), "window": int(counts[1]), "zone": int(counts[2])},
        }
    summary["source_overlap"] = {
        "train_val": len(sources["train"] & sources["val"]),
        "train_test": len(sources["train"] & sources["test"]),
        "val_test": len(sources["val"] & sources["test"]),
    }
    return summary


def write_floor500_yaml() -> Path:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    path = CONFIGS / "floor500.yaml"
    payload = {
        "path": str(FLOOR500.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: "door", 1: "window", 2: "zone"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def median_area(areas: list[float]) -> float | None:
    if not areas:
        return None
    return float(np.median(areas))


def prepare_all() -> dict:
    """Build the audit, the plan-level split, remapped labels, and dataset YAML files."""
    for folder in (CONFIGS, RESULTS, FIGURES, SPLITS, PREPARED_LABELS):
        folder.mkdir(parents=True, exist_ok=True)
    names = load_original_names()
    stats = count_architecture(names)
    trainable, excluded_rare, excluded_empty = trainable_from_counts(names, stats["box_counts"])
    id_map = {record["original_id"]: record["id"] for record in trainable}
    class_ids = [record["id"] for record in trainable]
    # plan_boxes are keyed by original ids. Convert for the split check.
    plan_boxes_new: dict[str, Counter[int]] = {}
    for plan, counts in stats["plan_boxes"].items():
        remapped: Counter[int] = Counter()
        for original_id, count in counts.items():
            if original_id in id_map:
                remapped[id_map[original_id]] += count
        plan_boxes_new[plan] = remapped
    # Plans that only had dropped classes still need a key so they can land in a split.
    for plan in stats["plan_images"]:
        plan_boxes_new.setdefault(plan, Counter())

    train_plans, val_plans, test_plans, split_notes = assign_plan_splits(plan_boxes_new, class_ids)
    rare_ids = [record["id"] for record in trainable if record["name"] in RARE_NAMES]
    subset_plans = choose_subset(train_plans, plan_boxes_new, rare_ids)

    ensure_image_junction()
    label_info = write_remapped_labels(id_map)
    probe = next(PREPARED_IMAGES.glob("*.png"))
    probe_label = label_path_for(PREPARED_IMAGES / probe.name)
    if not probe_label.exists() or "prepared" not in str(probe_label).lower():
        raise RuntimeError(f"Label lookup failed for {probe} -> {probe_label}")
    probe_rows = read_label_rows(probe_label)
    if probe_rows and max(row[0] for row in probe_rows) >= len(trainable):
        raise RuntimeError(f"Remapped label still has an original class id: {probe_label}")

    train_images = images_for_plans(train_plans)
    val_images = images_for_plans(val_plans)
    test_images = images_for_plans(test_plans)
    subset_images = images_for_plans(subset_plans)
    write_list(SPLITS / "train.txt", train_images)
    write_list(SPLITS / "val.txt", val_images)
    write_list(SPLITS / "test.txt", test_images)
    write_list(SPLITS / "subset250.txt", subset_images)
    (SPLITS / "subset250_plans.txt").write_text("\n".join(subset_plans) + "\n", encoding="utf-8")

    names_new = [record["name"] for record in trainable]
    write_dataset_yaml(CONFIGS / "architecture.yaml", SPLITS / "train.txt", SPLITS / "val.txt", SPLITS / "test.txt", names_new)
    write_dataset_yaml(CONFIGS / "architecture_subset.yaml", SPLITS / "subset250.txt", SPLITS / "val.txt", SPLITS / "test.txt", names_new)

    balance_lists = {}
    for mode in ("oversample", "oversample_cap"):
        balanced, info = build_balanced_list(subset_images, set(rare_ids), mode)
        list_path = SPLITS / f"subset250_{mode}.txt"
        write_list(list_path, balanced)
        yaml_path = CONFIGS / f"architecture_subset_{mode}.yaml"
        write_dataset_yaml(yaml_path, list_path, SPLITS / "val.txt", SPLITS / "test.txt", names_new)
        info_path = RESULTS / f"balance_subset_{mode}.json"
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        balance_lists[mode] = {"yaml": str(yaml_path), "images": len(balanced), "info": str(info_path)}

    split_box_counts = {
        "train": {names_new[k]: int(v) for k, v in sorted(class_ids_in_list(train_images).items())},
        "val": {names_new[k]: int(v) for k, v in sorted(class_ids_in_list(val_images).items())},
        "test": {names_new[k]: int(v) for k, v in sorted(class_ids_in_list(test_images).items())},
        "subset250": {names_new[k]: int(v) for k, v in sorted(class_ids_in_list(subset_images).items())},
    }
    figures = save_audit_figures(names, stats, trainable)
    floor = audit_floor500()
    floor_yaml = write_floor500_yaml()

    per_plan = list(stats["plan_images"].values())
    catalog = {
        "rule": f"A class is trainable when Architecture contains at least {MIN_BOXES} boxes.",
        "original_names": names,
        "box_counts": {name: int(stats["box_counts"].get(i, 0)) for i, name in enumerate(names)},
        "images_per_class": {name: int(stats["images_per_class"].get(i, 0)) for i, name in enumerate(names)},
        "median_box_area": {
            name: median_area(stats["areas_by_class"].get(i, [])) for i, name in enumerate(names)
        },
        "trainable": trainable,
        "excluded_rare": excluded_rare,
        "excluded_empty": excluded_empty,
        "rare_oversample_names": [record["name"] for record in trainable if record["name"] in RARE_NAMES],
        "n_images": stats["n_images"],
        "n_plans": stats["n_plans"],
        "empty_images": stats["empty_images"],
        "tiles_per_plan": {
            "min": int(min(per_plan)),
            "median": float(np.median(per_plan)),
            "max": int(max(per_plan)),
        },
        "splits": {
            "seed": SEED,
            "train_plans": len(train_plans),
            "val_plans": len(val_plans),
            "test_plans": len(test_plans),
            "subset_plans": len(subset_plans),
            "train_images": len(train_images),
            "val_images": len(val_images),
            "test_images": len(test_images),
            "subset_images": len(subset_images),
            "notes": split_notes,
            "box_counts": split_box_counts,
        },
        "label_rewrite": label_info,
        "floor500": floor,
        "floor500_yaml": str(floor_yaml),
        "figures": figures,
        "balance_lists": balance_lists,
        "modelnet40_present": MODELNET.exists(),
        "modelnet40_note": (
            "OFF meshes at data/ModelNet40 are the later website catalog. "
            "They are not used to train these detectors."
        ),
    }
    (RESULTS / "class_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (RESULTS / "audit_summary.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def _first_labeled(images: list[Path], count: int) -> list[Path]:
    chosen = []
    for image in images:
        if read_label_rows(label_path_for(image)):
            chosen.append(image)
        if len(chosen) >= count:
            break
    if len(chosen) < count:
        raise RuntimeError(f"Needed {count} labeled images and found {len(chosen)}.")
    return chosen


def _read_image_list(path: Path) -> list[Path]:
    return [Path(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_yaml(path: Path, root: Path, train_list: Path, val_list: Path, test_list: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(root),
        "train": str(train_list.absolute()),
        "val": str(val_list.absolute()),
        "test": str(test_list.absolute()),
        "names": {i: name for i, name in enumerate(names)},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_fast_configs() -> dict:
    """Point every training YAML at a small labeled slice. The full split files stay on disk."""
    import shutil

    for src_name, copy_name in (
        ("architecture.yaml", "architecture_full_split.yaml"),
        ("floor500.yaml", "floor500_full.yaml"),
    ):
        src = CONFIGS / src_name
        dest = CONFIGS / copy_name
        if src.exists() and not dest.exists():
            shutil.copy2(src, dest)

    catalog = json.loads((RESULTS / "class_catalog.json").read_text(encoding="utf-8"))
    names = [row["name"] for row in sorted(catalog["trainable"], key=lambda row: row["id"])]
    rare_ids = {row["id"] for row in catalog["trainable"] if row["name"] in set(RARE_NAMES)}
    train_images = _first_labeled(_read_image_list(SPLITS / "train.txt"), FAST_TRAIN_IMAGES)
    val_images = _first_labeled(_read_image_list(SPLITS / "val.txt"), FAST_VAL_IMAGES)
    test_images = _first_labeled(_read_image_list(SPLITS / "test.txt"), FAST_TEST_IMAGES)
    train_list = SPLITS / "fast_train.txt"
    val_list = SPLITS / "fast_val.txt"
    test_list = SPLITS / "fast_test.txt"
    write_list(train_list, train_images)
    write_list(val_list, val_images)
    write_list(test_list, test_images)
    for yaml_name in ("architecture.yaml", "architecture_subset.yaml"):
        _write_yaml(CONFIGS / yaml_name, PREPARED, train_list, val_list, test_list, names)
    balance = {}
    for mode in ("oversample", "oversample_cap"):
        balanced, info = build_balanced_list(train_images, rare_ids, mode)
        list_path = SPLITS / f"fast_{mode}.txt"
        write_list(list_path, balanced)
        _write_yaml(CONFIGS / f"architecture_subset_{mode}.yaml", PREPARED, list_path, val_list, test_list, names)
        balance[mode] = info

    def floor_labeled(split: str, count: int) -> list[Path]:
        folder = FLOOR500 / split / "images"
        images = sorted(folder.glob("*.jpg"))
        return _first_labeled(images, count)

    floor_train = floor_labeled("train", FAST_FLOOR_TRAIN)
    floor_val = floor_labeled("valid", FAST_FLOOR_VAL)
    floor_test = floor_labeled("test", FAST_FLOOR_TEST)
    floor_train_list = SPLITS / "fast_floor_train.txt"
    floor_val_list = SPLITS / "fast_floor_val.txt"
    floor_test_list = SPLITS / "fast_floor_test.txt"
    write_list(floor_train_list, floor_train)
    write_list(floor_val_list, floor_val)
    write_list(floor_test_list, floor_test)
    _write_yaml(
        CONFIGS / "floor500.yaml",
        FLOOR500,
        floor_train_list,
        floor_val_list,
        floor_test_list,
        ["door", "window", "zone"],
    )
    schedule = {
        "train_images": len(train_images),
        "val_images": len(val_images),
        "test_images": len(test_images),
        "floor_train_images": len(floor_train),
        "floor_val_images": len(floor_val),
        "floor_test_images": len(floor_test),
        "balance": {mode: {"images_out": info["images_out"]} for mode, info in balance.items()},
        "note": (
            f"Training uses {len(train_images)} Architecture tiles, {len(val_images)} validation tiles, "
            f"and {len(test_images)} test tiles, plus {len(floor_train)} Floor500 training images. "
            "The full plan split remains in prepared/architecture/splits."
        ),
    }
    (RESULTS / "fast_schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    return schedule


def main() -> None:
    catalog = prepare_all()
    print(f"Trainable classes: {[row['name'] for row in catalog['trainable']]}")
    print(f"Images train/val/test/subset: {catalog['splits']['train_images']}/"
          f"{catalog['splits']['val_images']}/{catalog['splits']['test_images']}/"
          f"{catalog['splits']['subset_images']}")
    print(f"Split notes: {len(catalog['splits']['notes'])}")
    print(f"Floor500 overlap: {catalog['floor500']['source_overlap']}")


if __name__ == "__main__":
    main()
