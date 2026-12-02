"""Class names, colors, and which local mesh stands in for each class."""

from __future__ import annotations

# Every name the user can assign, including classes the current detectors
# were not trained on. Sofa, wardrobe, and the other empty Architecture
# names stay available so a correction can name them.
CORRECTION_CLASSES = [
    "single door",
    "double door",
    "sliding door",
    "window",
    "bay window",
    "blind window",
    "opening symbol",
    "stair",
    "escalator",
    "elevator",
    "chair",
    "table",
    "sofa",
    "bed",
    "bedside cupboard",
    "TV cabinet",
    "half-height cabinet",
    "high cabinet",
    "wardrobe",
    "sink",
    "bath",
    "bath tub",
    "toilet",
    "squat toilet",
    "urinal",
    "refrigerator",
    "gas stove",
    "washing machine",
    "zone",
]

# ModelNet mesh folder, or None when the app builds a simple box.
MESH_KEY = {
    "single door": "door",
    "double door": "door",
    "sliding door": "door",
    "window": None,
    "bay window": None,
    "blind window": None,
    "opening symbol": None,
    "stair": "stairs",
    "escalator": "stairs",
    "elevator": None,
    "chair": "chair",
    "table": "table",
    "sofa": "sofa",
    "bed": "bed",
    "bedside cupboard": "night_stand",
    "TV cabinet": "tv_stand",
    "half-height cabinet": "dresser",
    "high cabinet": "wardrobe",
    "wardrobe": "wardrobe",
    "sink": "sink",
    "bath": "bathtub",
    "bath tub": "bathtub",
    "toilet": "toilet",
    "squat toilet": "toilet",
    "urinal": "toilet",
    "refrigerator": "dresser",
    "gas stove": None,
    "washing machine": "dresser",
    "zone": None,
}

# Height divided by the longer footprint side, after the mesh is stood upright.
TARGET_ASPECT = {
    "door": 2.2,
    "stairs": 0.7,
    "chair": 1.05,
    "table": 0.55,
    "desk": 0.7,
    "sofa": 0.55,
    "bed": 0.45,
    "night_stand": 0.9,
    "dresser": 1.15,
    "tv_stand": 0.6,
    "wardrobe": 1.7,
    "sink": 0.55,
    "bathtub": 0.5,
    "toilet": 0.85,
}

# Floor500 labels say "door". The catalog name for that mesh is "single door".
ALIASES = {"door": "single door"}

# Classes drawn as a thin upright plate instead of a chunky box.
WINDOW_CLASSES = {"window", "bay window", "blind window", "opening symbol"}
DOOR_CLASSES = {"single door", "double door", "sliding door"}
THIN_CLASSES = WINDOW_CLASSES

COLORS = {
    "single door": (196, 92, 62),
    "double door": (176, 72, 48),
    "sliding door": (214, 122, 78),
    "window": (70, 142, 196),
    "bay window": (90, 162, 210),
    "blind window": (120, 150, 170),
    "opening symbol": (140, 140, 150),
    "stair": (120, 110, 90),
    "escalator": (150, 130, 80),
    "elevator": (90, 100, 120),
    "chair": (62, 140, 98),
    "table": (176, 132, 64),
    "sofa": (92, 108, 176),
    "bed": (150, 96, 140),
    "bedside cupboard": (130, 110, 80),
    "TV cabinet": (80, 90, 110),
    "half-height cabinet": (168, 150, 96),
    "high cabinet": (140, 120, 80),
    "wardrobe": (110, 86, 64),
    "sink": (70, 160, 170),
    "bath": (80, 150, 180),
    "bath tub": (70, 140, 176),
    "toilet": (90, 170, 150),
    "squat toilet": (80, 150, 130),
    "urinal": (100, 160, 150),
    "refrigerator": (180, 190, 200),
    "gas stove": (180, 90, 70),
    "washing machine": (100, 140, 180),
    "zone": (230, 190, 70),
}


def canonical(class_name: str) -> str:
    return ALIASES.get(class_name, class_name)


def color_for(class_name: str) -> tuple[int, int, int]:
    name = canonical(class_name)
    return COLORS.get(name, (140, 140, 140))
