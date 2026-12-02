"""Load local OFF meshes and stand them on a floor-plan box."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .catalog import DOOR_CLASSES, MESH_KEY, TARGET_ASPECT, WINDOW_CLASSES, canonical
from .paths import MESHES


def read_off(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return vertices (N, 3) and triangle faces (M, 3)."""
    tokens = path.read_text(encoding="utf-8", errors="ignore").split()
    if not tokens:
        raise ValueError(f"Empty mesh: {path}")
    if tokens[0] == "OFF":
        counts_at = 1
    elif tokens[0].startswith("OFF"):
        tokens[0] = tokens[0][3:]
        counts_at = 0
    else:
        raise ValueError(f"Not an OFF mesh: {path}")
    vertex_count = int(tokens[counts_at])
    face_count = int(tokens[counts_at + 1])
    cursor = counts_at + 3
    vertices = np.asarray(tokens[cursor : cursor + vertex_count * 3], dtype=np.float64).reshape(vertex_count, 3)
    cursor += vertex_count * 3
    triangles: list[tuple[int, int, int]] = []
    for _ in range(face_count):
        corner_count = int(tokens[cursor])
        corners = [int(tokens[cursor + 1 + i]) for i in range(corner_count)]
        cursor += 1 + corner_count
        for index in range(1, len(corners) - 1):
            triangles.append((corners[0], corners[index], corners[index + 1]))
    if not triangles:
        raise ValueError(f"Mesh has no faces: {path}")
    return vertices, np.asarray(triangles, dtype=np.int32)


def _spans(vertices: np.ndarray) -> np.ndarray:
    return vertices.max(axis=0) - vertices.min(axis=0)


def _end_areas(vertices: np.ndarray, axis: int) -> tuple[float, float]:
    """Cross-section area at the high end and the low end of one axis."""
    column = vertices[:, axis]
    low = float(column.min())
    high = float(column.max())
    span = high - low
    if span < 1e-6:
        return 0.0, 0.0
    others = [index for index in range(3) if index != axis]

    def area(mask: np.ndarray) -> float:
        points = vertices[mask]
        if len(points) < 2:
            return 0.0
        extent = points[:, others].max(axis=0) - points[:, others].min(axis=0)
        return float(extent[0] * extent[1])

    return area(column >= low + 0.75 * span), area(column <= low + 0.25 * span)


def _with_up_axis(vertices: np.ndarray, up_axis: int, flip: bool) -> np.ndarray:
    """Map up_axis onto local y, and the longer of the other two axes onto local x."""
    horizontal = [axis for axis in range(3) if axis != up_axis]
    spans = _spans(vertices)
    if spans[horizontal[0]] < spans[horizontal[1]]:
        horizontal = [horizontal[1], horizontal[0]]
    oriented = vertices[:, [horizontal[0], up_axis, horizontal[1]]]
    if flip:
        oriented = oriented.copy()
        oriented[:, 1] *= -1.0
    return oriented


def stand_upright(vertices: np.ndarray, mesh_key: str | None) -> np.ndarray:
    """Put the mesh on y = 0 with a plausible up axis, centered in x and z."""
    target = TARGET_ASPECT.get(mesh_key or "", 0.8)
    # A tabletop is a broad slab on legs. That slab must face up, even when the
    # table is longer than it is tall.
    slab_axis = None
    slab_flip = False
    best_ratio = 3.0
    for axis in range(3):
        top_area, bottom_area = _end_areas(vertices, axis)
        ratio = max(top_area, bottom_area) / max(min(top_area, bottom_area), 1.0)
        if ratio > best_ratio:
            best_ratio = ratio
            slab_axis = axis
            slab_flip = bottom_area > top_area
    if slab_axis is not None:
        best = _with_up_axis(vertices, slab_axis, slab_flip)
    else:
        best_score = None
        best = vertices
        for up_axis in range(3):
            horizontal = [axis for axis in range(3) if axis != up_axis]
            for swap in (False, True):
                order = [horizontal[1], up_axis, horizontal[0]] if swap else [horizontal[0], up_axis, horizontal[1]]
                oriented = vertices[:, order]
                span = _spans(oriented)
                footprint = max(float(span[0]), float(span[2]), 1e-6)
                aspect = float(span[1]) / footprint
                score = abs(np.log(max(aspect, 1e-3)) - np.log(target))
                if best_score is None or score < best_score:
                    best_score = score
                    best = oriented
    best = best - best.mean(axis=0)
    span = _spans(best)
    largest = max(float(span.max()), 1.0)
    for axis in (0, 2):
        if span[axis] < 1e-4 * largest:
            # Some ModelNet sheets, such as the door, are only one vertex thick.
            shift = largest * 0.02
            best = best.copy()
            best[::2, axis] -= shift
            best[1::2, axis] += shift
    span = _spans(best)
    footprint = max(float(span[0]), float(span[2]), 1e-6)
    height = max(float(span[1]), 1e-6)
    best[:, 0] /= footprint
    best[:, 2] /= footprint
    best[:, 1] = (best[:, 1] - best[:, 1].min()) / height * target
    return best


def fit_to_box(vertices: np.ndarray, width: float, depth: float) -> np.ndarray:
    """Stretch the footprint onto the detection box. The long side follows the box."""
    fitted = vertices.copy()
    span = _spans(fitted)
    span[span < 1e-6] = 1.0
    mesh_long_on_x = span[0] >= span[2]
    box_long_on_x = width >= depth
    if mesh_long_on_x != box_long_on_x:
        fitted = fitted[:, [2, 1, 0]]
        span = _spans(fitted)
        span[span < 1e-6] = 1.0
    scale_x = width / span[0]
    scale_z = depth / span[2]
    # Height follows the shorter side, so a long table stays a table instead of a wall.
    scale_y = min(width, depth) / max(float(span[0]), float(span[2]))
    fitted[:, 0] *= scale_x
    fitted[:, 1] *= scale_y
    fitted[:, 2] *= scale_z
    return fitted


def _solid(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    """An axis-aligned box. Local y is up."""
    vertices = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.vstack([part[0] for part in parts])
    faces = []
    offset = 0
    for part_vertices, part_faces in parts:
        faces.append(part_faces + offset)
        offset += len(part_vertices)
    return vertices, np.vstack(faces)


def _furniture(name: str, width: float, depth: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A simple piece whose footprint is exactly the label box. Local y is up."""
    x = width / 2.0
    z = depth / 2.0
    short = min(width, depth)
    if name == "table":
        height = short * 0.5
        top = max(5.0, height * 0.12)
        leg = max(4.0, short * 0.08)
        inset_x = min(x * 0.25, leg * 1.4)
        inset_z = min(z * 0.25, leg * 1.4)
        parts = [_solid(-x, x, height - top, height, -z, z)]
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cx = sx * (x - inset_x)
                cz = sz * (z - inset_z)
                parts.append(_solid(cx - leg / 2.0, cx + leg / 2.0, 0.0, height - top, cz - leg / 2.0, cz + leg / 2.0))
        return _merge(parts)
    if name == "chair":
        height = short * 0.95
        seat = height * 0.46
        leg = max(3.0, short * 0.1)
        parts = [_solid(-x * 0.86, x * 0.86, seat * 0.82, seat, -z * 0.86, z * 0.86)]
        parts.append(_solid(-x * 0.86, x * 0.86, seat, height, -z * 0.86, -z * 0.86 + max(4.0, depth * 0.16)))
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cx = sx * (x * 0.7)
                cz = sz * (z * 0.7)
                parts.append(_solid(cx - leg / 2.0, cx + leg / 2.0, 0.0, seat * 0.82, cz - leg / 2.0, cz + leg / 2.0))
        return _merge(parts)
    if name == "sofa":
        height = short * 0.55
        seat = height * 0.48
        back = max(6.0, depth * 0.22)
        arm = max(6.0, width * 0.08)
        parts = [
            _solid(-x, x, 0.0, seat * 0.45, -z, z),
            _solid(-x + arm, x - arm, seat * 0.45, seat, -z + back, z),
            _solid(-x, x, seat * 0.45, height, -z, -z + back),
            _solid(-x, -x + arm, seat * 0.45, height * 0.82, -z, z),
            _solid(x - arm, x, seat * 0.45, height * 0.82, -z, z),
        ]
        return _merge(parts)
    if name == "bed":
        mattress = short * 0.22
        head = short * 0.55
        board = max(8.0, short * 0.12)
        # Headboard toward local +z, which is the top of the plan.
        parts = [
            _solid(-x * 0.92, x * 0.92, 0.0, mattress, -z * 0.9, z * 0.72),
            _solid(-x, x, 0.0, head, z * 0.72, z),
            _solid(-x * 0.55, x * 0.55, mattress, mattress + board * 0.35, z * 0.35, z * 0.68),
        ]
        return _merge(parts)
    if name == "toilet":
        height = short * 0.72
        parts = [
            _solid(-x * 0.72, x * 0.72, 0.0, height * 0.55, -z * 0.15, z * 0.85),
            _solid(-x * 0.7, x * 0.7, height * 0.55, height, z * 0.25, z * 0.95),
        ]
        return _merge(parts)
    if name == "sink":
        height = short * 0.55
        parts = [
            _solid(-x * 0.9, x * 0.9, 0.0, height * 0.72, -z * 0.9, z * 0.9),
            _solid(-x * 0.55, x * 0.55, height * 0.72, height, -z * 0.45, z * 0.45),
        ]
        return _merge(parts)
    if name == "bath":
        height = short * 0.42
        wall = max(5.0, short * 0.12)
        parts = [
            _solid(-x, x, 0.0, height * 0.35, -z, z),
            _solid(-x, x, height * 0.35, height, -z, -z + wall),
            _solid(-x, x, height * 0.35, height, z - wall, z),
            _solid(-x, -x + wall, height * 0.35, height, -z, z),
            _solid(x - wall, x, height * 0.35, height, -z, z),
        ]
        return _merge(parts)
    return None


def box_vertices(width: float, depth: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    x = width / 2.0
    z = depth / 2.0
    vertices = np.array(
        [
            [-x, 0, -z],
            [x, 0, -z],
            [x, 0, z],
            [-x, 0, z],
            [-x, height, -z],
            [x, height, -z],
            [x, height, z],
            [-x, height, z],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return vertices, faces


_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def cached_mesh(mesh_key: str) -> tuple[np.ndarray, np.ndarray] | None:
    if mesh_key in _CACHE:
        return _CACHE[mesh_key]
    path = MESHES / mesh_key / f"{mesh_key}.off"
    if not path.exists():
        return None
    vertices, faces = read_off(path)
    span = _spans(vertices)
    # A sheet with no thickness, such as the copied door, becomes a spike. Use a box instead.
    if span.min() <= 1e-6 or span.min() < 1e-3 * max(float(span.max()), 1.0):
        _CACHE[mesh_key] = None
        return None
    upright = stand_upright(vertices, mesh_key)
    _CACHE[mesh_key] = (upright, faces)
    return _CACHE[mesh_key]


def _wall_opening(width: float, depth: float, thickness_ratio: float) -> tuple[float, float, float]:
    """A thin leaf inside the detection box. Returns size x, size z, and the opening length."""
    width = max(width, 8.0)
    depth = max(depth, 8.0)
    long_side = max(width, depth)
    short_side = min(width, depth)
    # A square box is a door swing, so the leaf is one side of it rather than the whole square.
    opening = short_side if short_side > long_side * 0.55 else long_side
    thickness = min(short_side, max(8.0, opening * thickness_ratio))
    if width >= depth:
        return opening, thickness, opening
    return thickness, opening, opening


def mesh_for_object(
    class_name: str, width: float, depth: float, plan_span: float | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Vertices centered on x/z, standing on y = 0, sized to the box."""
    name = canonical(class_name)
    width = max(float(width), 1.0)
    depth = max(float(depth), 1.0)
    if name == "zone":
        height = max(4.0, 0.012 * min(width, depth))
        vertices, faces = box_vertices(width, depth, height)
        vertices[:, 1] += 1.5
        return vertices, faces
    if name in DOOR_CLASSES or name in WINDOW_CLASSES:
        size_x, size_z, opening = _wall_opening(width, depth, 0.1 if name in DOOR_CLASSES else 0.16)
        if plan_span:
            # A door on a whole-plan sheet is a small fraction of the sheet. A box
            # several times larger than that is a bad region, not a doorway.
            limit = plan_span * (0.08 if name in DOOR_CLASSES else 0.14)
            if opening > limit * 2.0:
                return None
            if opening > limit > 1.0:
                scale = limit / opening
                size_x *= scale
                size_z *= scale
                opening = limit
        if name in DOOR_CLASSES:
            return box_vertices(size_x, size_z, opening * 2.15)
        glass_height = max(28.0, min(opening * 0.48, (plan_span or opening) * 0.06))
        vertices, faces = box_vertices(size_x, size_z, glass_height)
        vertices[:, 1] += 6.0
        return vertices, faces
    built = _furniture(name, width, depth)
    if built is not None:
        return built
    mesh_key = MESH_KEY.get(name)
    loaded = cached_mesh(mesh_key) if mesh_key else None
    if loaded is None:
        aspect = TARGET_ASPECT.get(mesh_key or "", 0.8)
        height = max(6.0, aspect * max(width, depth))
        return box_vertices(max(width, 8.0), max(depth, 8.0), height)
    upright, faces = loaded
    return fit_to_box(upright, max(width, 8.0), max(depth, 8.0)), faces


def place_on_floor(vertices: np.ndarray, center_x: float, center_y: float) -> np.ndarray:
    """Local axes are x, up, depth. The 3D view uses z as up and y as image depth."""
    placed = np.empty_like(vertices)
    placed[:, 0] = vertices[:, 0] + center_x
    placed[:, 1] = vertices[:, 2] + center_y
    placed[:, 2] = vertices[:, 1]
    return placed
