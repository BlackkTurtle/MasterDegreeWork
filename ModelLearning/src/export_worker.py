"""Export one checkpoint to ONNX in a fresh process."""

from __future__ import annotations

import sys
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    weights = sys.argv[1]
    result_path = Path(sys.argv[2])
    exported = Path(YOLO(weights).export(format="onnx", imgsz=640, device=0))
    result_path.write_text(str(exported.resolve()), encoding="utf-8")


if __name__ == "__main__":
    main()
