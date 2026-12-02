"""Presentation figures: one distribution, one sample table, one class cloud per dataset."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ModelLearning" / "data"
OUT = Path(__file__).resolve().parent

ARCH_NAMES = [
    "single door", "double door", "sliding door", "window", "bay window", "blind window",
    "opening symbol", "stair", "gas stove", "refrigerator", "washing machine", "sofa",
    "bed", "chair", "table", "bedside cupboard", "TV cabinet", "half-height cabinet",
    "high cabinet", "wardrobe", "sink", "bath", "bath tub", "squat toilet", "urinal",
    "toilet", "elevator", "escalator",
]
FLOOR_NAMES = ["door", "window", "zone"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})


def box_counts(folder: Path) -> np.ndarray:
    counts = []
    for path in folder.glob("*.txt"):
        text = path.read_text(encoding="utf-8").strip()
        counts.append(0 if not text else len(text.splitlines()))
    return np.asarray(counts, dtype=float)


def density(values: np.ndarray, title: str, xlabel: str, dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    # A handful of integer values is a bar chart. A KDE would invent valleys between 0, 1 and 2.
    if values.max() <= 30:
        levels = np.arange(0, int(values.max()) + 1)
        heights = [(values == level).sum() for level in levels]
        ax.bar(levels, heights, width=0.72, color="#9ecae1", edgecolor="#08519c", linewidth=0.6)
        ax.set_xticks(levels)
        ax.set_xlim(-0.6, float(levels[-1]) + 0.6)
        ax.set_ylabel("Зображень", fontsize=11)
    else:
        hi = float(np.quantile(values, 0.995))
        limit = hi * 1.08 if values.max() > hi * 1.6 else float(values.max()) * 1.05
        shown = values[values <= limit] if limit < values.max() else values
        xs = np.linspace(0, limit, 400)
        kde = gaussian_kde(shown)
        ax.fill_between(xs, kde(xs), color="#9ecae1", linewidth=0)
        ax.plot(xs, kde(xs), color="#08519c", linewidth=1.3)
        ax.set_xlim(0, limit)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Щільність", fontsize=11)
    ax.set_title(title, loc="left", fontsize=13, pad=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)


def table_image(frame: pd.DataFrame, dest: Path) -> None:
    fig_w = max(8.2, 1.35 * frame.shape[1] + 2)
    fig_h = 0.48 * (len(frame) + 1) + 0.35
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.axis("off")
    shown = frame.astype(str)
    widget = ax.table(
        cellText=shown.values,
        colLabels=list(shown.columns),
        loc="center",
        cellLoc="left",
    )
    widget.auto_set_font_size(False)
    widget.set_fontsize(10)
    widget.scale(1, 1.45)
    for (row, col), cell in widget.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#f3f3f3")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("white")
        cell.PAD = 0.08
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _collides(layout) -> bool:
    boxes = []
    for item in layout:
        word = item[0][0]
        font_size = item[1]
        y, x = item[2]
        orientation = item[3]
        width = font_size * max(len(word), 1) * (0.62 if orientation != 2 else 0.95)
        height = font_size * (max(len(word), 1) * 0.58 if orientation == 2 else 1.05)
        boxes.append((x, y, x + width, y + height))
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            gap = 4
            if left[0] < right[2] + gap and right[0] < left[2] + gap and left[1] < right[3] + gap and right[1] < left[3] + gap:
                return True
    return False


def cloud(weights: dict[str, int], dest: Path) -> None:
    positive = {name: int(count) for name, count in weights.items() if count > 0}
    if len(positive) <= 4:
        fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
        ax.set_xlim(0, len(positive))
        ax.set_ylim(0, 1)
        ax.axis("off")
        colors = ["#2a6f4e", "#5b3d86", "#1f6f8b", "#8a6a12"]
        ranked = sorted(positive.items(), key=lambda item: item[1], reverse=True)
        biggest = max(positive.values())
        slots = [(0.5, 0.62), (1.5, 0.38), (2.5, 0.58), (3.5, 0.42)]
        for (name, count), (x, y), color in zip(ranked, slots, colors):
            ax.text(
                x, y, name, ha="center", va="center", color=color,
                fontsize=34 + 28 * count / biggest,
            )
        fig.tight_layout(pad=0.2)
        fig.savefig(dest, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        return
    spread = max(positive.values()) / max(1, min(positive.values()))
    image = None
    for seed in range(40):
        candidate = WordCloud(
            width=1500,
            height=860,
            background_color="white",
            colormap="viridis",
            prefer_horizontal=0.9,
            relative_scaling=0.25 if spread < 8 else 0.4,
            min_font_size=13,
            max_font_size=68 if len(positive) > 12 else 120,
            margin=8,
            random_state=seed,
            collocations=False,
            regexp=r"\S+",
        ).generate_from_frequencies(positive)
        if len(candidate.layout_) == len(positive) and not _collides(candidate.layout_):
            image = candidate
            break
    if image is None:
        image = candidate
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    ax.imshow(image, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def off_counts(path: Path) -> tuple[int, int]:
    with path.open(encoding="utf-8", errors="ignore") as handle:
        header = handle.readline().strip()
        if header == "OFF":
            header = handle.readline().strip()
        elif header.startswith("OFF"):
            header = header[3:].strip()
        parts = header.split()
    return int(parts[0]), int(parts[1])


def architecture(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels = DATA / "Architecture" / "labels"
    counts = box_counts(labels)
    density(
        counts,
        "Кількість об'єктів на одному тайлі",
        "Об'єктів на тайлі",
        out / "distribution.png",
    )
    wanted = {
        0: "single door",
        3: "window",
        7: "stair",
        14: "table",
        20: "sink",
        25: "toilet",
    }
    found: dict[int, tuple[str, list[str]]] = {}
    for path in sorted(labels.glob("*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if class_id in wanted and class_id not in found:
                found[class_id] = (path.stem, parts[1:])
        if len(found) == len(wanted):
            break
    rows = []
    for class_id in wanted:
        stem, coords = found[class_id]
        rows.append({
            "image": stem,
            "class": wanted[class_id],
            "x": f"{float(coords[0]):.3f}",
            "y": f"{float(coords[1]):.3f}",
            "w": f"{float(coords[2]):.3f}",
            "h": f"{float(coords[3]):.3f}",
        })
    table_image(pd.DataFrame(rows), out / "sample_table.png")
    totals = Counter()
    for path in labels.glob("*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                totals[ARCH_NAMES[int(parts[0])]] += 1
    cloud(totals, out / "class_cloud.png")
    print(
        f"Architecture tiles={len(counts)} empty={int((counts == 0).sum())} "
        f"boxes={int(counts.sum())} median={np.median(counts):.0f} max={counts.max():.0f}"
    )


def floor500(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    folders = [DATA / "Floor500" / split / "labels" for split in ("train", "valid", "test")]
    counts = np.concatenate([box_counts(folder) for folder in folders])
    density(
        counts,
        "Кількість об'єктів на одному плані",
        "Об'єктів на плані",
        out / "distribution.png",
    )
    rows = []
    used_plans: set[str] = set()
    per_class: Counter[str] = Counter()
    for folder in folders:
        for path in sorted(folder.glob("*.txt")):
            plan_id = path.stem.split("_png")[0]
            if plan_id in used_plans:
                continue
            lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for parts in lines:
                name = FLOOR_NAMES[int(parts[0])]
                if per_class[name] >= 2:
                    continue
                rows.append({
                    "image": plan_id,
                    "class": name,
                    "x": f"{float(parts[1]):.3f}",
                    "y": f"{float(parts[2]):.3f}",
                    "w": f"{float(parts[3]):.3f}",
                    "h": f"{float(parts[4]):.3f}",
                })
                per_class[name] += 1
                used_plans.add(plan_id)
                break
            if len(rows) >= 6:
                break
        if len(rows) >= 6:
            break
    order = {"door": 0, "window": 1, "zone": 2}
    rows.sort(key=lambda row: (order[row["class"]], row["image"]))
    table_image(pd.DataFrame(rows), out / "sample_table.png")
    totals = Counter()
    for folder in folders:
        for path in folder.glob("*.txt"):
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    totals[FLOOR_NAMES[int(parts[0])]] += 1
    cloud(totals, out / "class_cloud.png")
    print(
        f"Floor500 plans={len(counts)} empty={int((counts == 0).sum())} "
        f"boxes={int(counts.sum())} median={np.median(counts):.0f} max={counts.max():.0f} {dict(totals)}"
    )


def modelnet(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "ModelNet40" / "metadata_modelnet40.csv")
    mesh_root = DATA / "ModelNet40" / "ModelNet40"
    # The csv path column renames a few folders (flower/ for flower_pot/).
    by_stem = {path.stem: path for path in mesh_root.rglob("*.off")}
    vertices = []
    faces = []
    classes = []
    for object_id in meta["object_id"]:
        path = by_stem[object_id]
        n_vertices, n_faces = off_counts(path)
        vertices.append(n_vertices)
        faces.append(n_faces)
        classes.append(path.parents[1].name)
    meta["vertices"] = vertices
    meta["faces"] = faces
    meta["class"] = classes
    density(
        meta["vertices"].to_numpy(dtype=float),
        "Кількість вершин у 3D-моделі",
        "Вершин у моделі",
        out / "distribution.png",
    )
    prefer = ["bed", "chair", "sofa", "table", "toilet", "sink"]
    picked = []
    for name in prefer:
        match = meta[meta["class"] == name]
        if match.empty:
            continue
        picked.append(match.iloc[0])
    sample = pd.DataFrame(picked)[["object_id", "class", "split", "vertices", "faces"]]
    table_image(sample, out / "sample_table.png")
    cloud(meta["class"].value_counts().to_dict(), out / "class_cloud.png")
    print(
        f"ModelNet40 models={len(meta)} classes={meta['class'].nunique()} "
        f"vertices median={meta['vertices'].median():.0f} max={meta['vertices'].max()}"
    )


def modelnet_cloud(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    mesh_root = DATA / "ModelNet40" / "ModelNet40"
    weights = {
        folder.name: sum(1 for _ in folder.rglob("*.off"))
        for folder in mesh_root.iterdir()
        if folder.is_dir()
    }
    cloud(weights, out / "class_cloud.png")
    print("ModelNet40 cloud", len(weights), "classes")


if __name__ == "__main__":
    architecture(OUT / "Architecture")
    floor500(OUT / "Floor500")
    modelnet_cloud(OUT / "ModelNet40")
