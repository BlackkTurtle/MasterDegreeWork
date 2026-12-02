"""Project paths. Raw datasets are never rewritten."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCH_IMAGES = DATA / "Architecture" / "images"
ARCH_LABELS = DATA / "Architecture" / "labels"
ARCH_YAML = DATA / "Architecture" / "data.yaml"
FLOOR500 = DATA / "Floor500"
MODELNET = DATA / "ModelNet40" / "ModelNet40"

PREPARED = ROOT / "prepared" / "architecture"
PREPARED_IMAGES = PREPARED / "images"
PREPARED_LABELS = PREPARED / "labels"
SPLITS = PREPARED / "splits"

CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RUNS = ROOT / "runs"
MODELS = ROOT / "models"

MIN_BOXES = 30
SEED = 42
SUBSET_PLANS = 250
# Short schedule: notebooks 02-05 stay under half an hour on the 4 GB GPU.
FAST_TRAIN_IMAGES = 32
FAST_VAL_IMAGES = 16
FAST_TEST_IMAGES = 16
FAST_FLOOR_TRAIN = 24
FAST_FLOOR_VAL = 8
FAST_FLOOR_TEST = 8
FAST_EPOCHS = 1
FAST_FINAL_EPOCHS = 1
# Empty tiles are capped at 10% of the training list. The raw set is about 26% empty.
EMPTY_FRACTION = 0.10
# An image that contains a rare class is repeated at most this many times.
MAX_REPEAT = 8
RARE_NAMES = (
    "refrigerator",
    "chair",
    "bath",
    "half-height cabinet",
    "escalator",
)
