"""Paths inside the Project folder. Nothing here reads ModelLearning."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
WEIGHTS = ASSETS / "weights"
MESHES = ASSETS / "meshes"
CORRECTIONS = ROOT / "corrections"
ARCHITECTURE_WEIGHTS = WEIGHTS / "architecture_best.pt"
FLOOR500_WEIGHTS = WEIGHTS / "floor500_best.pt"
