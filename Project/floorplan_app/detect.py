"""Run the local floor-plan detectors. Weights live in Project/assets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .paths import ARCHITECTURE_WEIGHTS, FLOOR500_WEIGHTS


@dataclass
class FloorObject:
    id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source: str
    corrected: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def depth(self) -> float:
        return abs(self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


def _iou(a: FloorObject, b: FloorObject) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.width * a.depth + b.width * b.depth - inter
    return inter / union if union > 0 else 0.0


def _family(class_name: str) -> str:
    from .catalog import MESH_KEY

    return MESH_KEY.get(class_name) or class_name


def merge_overlaps(objects: list[FloorObject], iou_limit: float = 0.5) -> list[FloorObject]:
    ordered = sorted(objects, key=lambda item: item.confidence, reverse=True)
    kept: list[FloorObject] = []
    for candidate in ordered:
        if any(_iou(candidate, other) >= iou_limit and _family(candidate.class_name) == _family(other.class_name) for other in kept):
            continue
        kept.append(candidate)
    for index, item in enumerate(kept, start=1):
        item.id = index
    return kept


class Detector:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def _model(self, source: str, path):
        if source not in self._models:
            from ultralytics import YOLO

            self._models[source] = YOLO(str(path))
        return self._models[source]

    def detect(self, image_bgr: np.ndarray, confidence: float, image_path: Path | None = None) -> tuple[list[FloorObject], str]:
        import torch

        from .labels import objects_from_labels

        height, width = image_bgr.shape[:2]
        labeled = objects_from_labels(image_path, width, height) if image_path else []
        device = 0 if torch.cuda.is_available() else "cpu"
        found: list[FloorObject] = []
        jobs = []
        if ARCHITECTURE_WEIGHTS.exists():
            jobs.append(("architecture", ARCHITECTURE_WEIGHTS))
        if FLOOR500_WEIGHTS.exists():
            jobs.append(("floor500", FLOOR500_WEIGHTS))
        if not jobs and not labeled:
            raise FileNotFoundError("No detector weights in Project/assets/weights.")
        # The short training runs peak around 0.004, below the slider, so collect
        # every candidate and apply the slider afterwards.
        for source, path in jobs:
            model = self._model(source, path)
            result = model.predict(image_bgr, conf=0.001, imgsz=640, device=device, verbose=False)[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            names = result.names
            xyxy = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            for box, score, class_id in zip(xyxy, scores, classes):
                found.append(
                    FloorObject(
                        id=0,
                        class_name=str(names[int(class_id)]),
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        confidence=float(score),
                        source=source,
                    )
                )
        strong = [item for item in found if item.confidence >= confidence]
        note = ""
        if labeled:
            chosen = labeled + strong
            note = f"Loaded {len(labeled)} objects from the dataset labels."
            if strong:
                note += f" The model added {len(strong)} more."
        elif strong:
            chosen = strong
        elif found:
            chosen = sorted(found, key=lambda item: item.confidence, reverse=True)[:25]
            best = chosen[0].confidence
            note = (
                f"No box reached confidence {confidence:.2f}. "
                f"Showing the {len(chosen)} strongest model boxes (best {best:.3f})."
            )
        else:
            chosen = []
            note = "The model did not propose any objects."
        return merge_overlaps(chosen), note
