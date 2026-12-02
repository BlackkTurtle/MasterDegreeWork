"""Read YOLO label files that sit beside a test image."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from .detect import FloorObject


def label_file_for(image: Path) -> Path | None:
    sibling = image.with_suffix(".txt")
    if sibling.is_file():
        return sibling
    text = str(image)
    needle = f"{os.sep}images{os.sep}"
    if needle not in text:
        return None
    candidate = Path(f"{os.sep}labels{os.sep}".join(text.rsplit(needle, 1))).with_suffix(".txt")
    return candidate if candidate.is_file() else None


def _names_near(image: Path) -> list[str] | None:
    for parent in image.parents:
        for candidate in (parent / "data.yaml", parent / "data.yml"):
            if not candidate.is_file():
                continue
            payload = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            names = payload.get("names")
            if isinstance(names, dict):
                return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
            if isinstance(names, list):
                return [str(name) for name in names]
        if parent == parent.parent:
            break
    return None


def objects_from_labels(image: Path, width: int, height: int) -> list[FloorObject]:
    path = label_file_for(image)
    if path is None:
        return []
    names = _names_near(image) or []
    found: list[FloorObject] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        x, y, w, h = (float(value) for value in parts[1:5])
        if w <= 0 or h <= 0:
            continue
        name = names[class_id] if class_id < len(names) else f"class {class_id}"
        found.append(
            FloorObject(
                id=0,
                class_name=name,
                x1=(x - w / 2.0) * width,
                y1=(y - h / 2.0) * height,
                x2=(x + w / 2.0) * width,
                y2=(y + h / 2.0) * height,
                confidence=1.0,
                source="dataset",
            )
        )
    return found
