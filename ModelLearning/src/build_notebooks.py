"""Create the five experiment notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)

BOOT = """from pathlib import Path
import os
import sys

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
print(ROOT)
"""


def write(name: str, cells: list) -> None:
    notebook = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    path = OUT / name
    nbformat.write(notebook, path)
    print(path)


write(
    "01_data_audit.ipynb",
    [
        new_markdown_cell(
            """# 01. Data audit and splits

Architecture is a set of 640×640 CAD tiles with 28 class names. Floor500 is a smaller set of hand-drawn plans labeled only as door, window, and zone. This notebook counts what the labels actually contain, keeps classes with at least 30 boxes, and splits Architecture by plan id so tiles from the same drawing cannot leak between train, validation, and test.

ModelNet40 meshes are already on disk for the later 3D catalog. They are not used here.
"""
        ),
        new_code_cell(BOOT + """
from IPython.display import Image, Markdown, display
import json
import pandas as pd
from src.data import prepare_all

catalog = prepare_all()
names = pd.DataFrame([
    {
        "name": name,
        "boxes": catalog["box_counts"][name],
        "images": catalog["images_per_class"][name],
        "median_area": catalog["median_box_area"][name],
        "trainable": name in {row["name"] for row in catalog["trainable"]},
    }
    for name in catalog["original_names"]
])
display(names)
print("splits", {k: catalog["splits"][k] for k in ["train_plans", "val_plans", "test_plans", "subset_plans", "train_images", "val_images", "test_images", "subset_images"]})
print("split notes")
for note in catalog["splits"]["notes"]:
    print("-", note)
print("box counts by split")
display(pd.DataFrame(catalog["splits"]["box_counts"]))
print("Floor500", json.dumps(catalog["floor500"], indent=2))
"""),
        new_code_cell("""
from IPython.display import Image, display
for key in ["class_histogram", "tiles_per_plan", "trainable_examples", "original_bed", "original_chair"]:
    path = catalog["figures"].get(key)
    if path:
        print(key)
        display(Image(filename=path))
"""),
        new_markdown_cell(
            """## What the counts mean

Twelve classes have at least 30 boxes and are the training label space: single door, window, stair, refrigerator, chair, table, half-height cabinet, sink, bath, toilet, elevator, and escalator. Bed (24), high cabinet (8), bay window (4), and squat toilet (2) are too rare for a stable validation score. Sofa, wardrobe, TV cabinet, bedside cupboard, and the other zero-count names stay in `results/class_catalog.json` for the future app, but this dataset cannot teach them.

The bed and chair sheets use the original class ids. Chair boxes are small and sit on the chair symbols, including the repeated seats in an auditorium, so chair stays in the trained label space. Bed boxes do not. The four sampled bed labels are large rectangles over bathrooms and whole room regions, not tight outlines of a bed. Bed also has only 24 boxes, which is below the 30-box rule, so it is excluded for both reasons. Sofa, wardrobe, and the other empty names stay in `results/class_catalog.json` for the future app, but this dataset cannot teach them.

Floor500 has no shared source id across train, validation, and test, so its published split is used as-is. The 250-plan subset is drawn from the Architecture training plans only. Validation and test plans are never used for training, including the ablations.
"""
        ),
    ],
)

write(
    "02_model_comparison.ipynb",
    [
        new_markdown_cell(
            """# 02. Architectures and COCO pretraining

The detector has to run in a website on a laptop GPU (RTX 3050, 4 GB), so the candidates are small YOLO models. The question is whether ImageNet/COCO photograph features help on CAD line drawings, and whether YOLO11n is worth using instead of YOLOv8n.

All eligible runs train for 1 epoch on the same 32 labeled training tiles and are scored on 16 validation tiles. YOLOv8s uses batch 4. The RT-DETR-L smoke test is 1 epoch at 320 px; if it runs out of memory, that failure is recorded and it is not a candidate. The full plan split stays on disk.

- H1. COCO pretrained weights beat training from scratch.
- H2. YOLO11n matches or beats YOLOv8n at a similar size.
"""
        ),
        new_code_cell(BOOT + """
from IPython.display import Markdown, display
import pandas as pd
from src.train import run_comparison
from src.findings import comparison_text

rows = run_comparison()
frame = pd.DataFrame(rows)
cols = [c for c in ["run_name", "status", "map50", "map50_95", "macro_map50_95", "precision", "recall", "minutes", "batch", "params", "inference_ms"] if c in frame.columns]
display(frame[cols])
display(Markdown(comparison_text(rows)))
"""),
    ],
)

write(
    "03_finetune_and_balance.ipynb",
    [
        new_markdown_cell(
            """# 03. Fine-tuning and class balance

The comparison picks the better nano model. This notebook changes how that model is adapted, then how the training list treats rare classes. Macro mAP50-95 is the mean of the per-class AP50-95 values for classes present in the validation set. Overall mAP50-95 is reported beside it.

Fine-tuning on the same 32 tiles:

- full network, default learning rate (the comparison run, 1 epoch)
- frozen backbone (`freeze=10`, 1 epoch)
- two-stage: 1 epoch frozen, then 1 epoch unfrozen
- full network at learning rate `1e-4` for 1 epoch

Balance, using the better of those settings:

- no rebalance
- oversample images that contain refrigerator, chair, bath, half-height cabinet, or escalator (at most 8 repeats)
- the same oversampling, plus a cap that keeps empty tiles at 10% of the list

- H3. Full fine-tuning beats a frozen backbone.
- H4. Oversampling rare classes and capping empty tiles raises macro mAP more than overall mAP.
"""
        ),
        new_code_cell(BOOT + """
from IPython.display import Markdown, display
import pandas as pd
from src.train import run_finetune, run_balance
from src.findings import finetune_text, balance_text

finetune = run_finetune()
ft = pd.DataFrame(finetune)
cols = [c for c in ["run_name", "status", "map50", "map50_95", "macro_map50_95", "precision", "recall", "minutes", "freeze", "lr0"] if c in ft.columns]
display(ft[cols])
display(Markdown(finetune_text(finetune)))

balance = run_balance()
bal = pd.DataFrame(balance)
cols = [c for c in ["run_name", "balance", "status", "map50", "map50_95", "macro_map50_95", "precision", "recall", "minutes"] if c in bal.columns]
display(bal[cols])
display(Markdown(balance_text(balance)))
"""),
    ],
)

write(
    "04_train_final_models.ipynb",
    [
        new_markdown_cell(
            """# 04. Final models and the CAD-to-sketch test

The Architecture model uses the best short-run architecture, the better fine-tune setting, and the better balance rule. It trains for 1 epoch on the same 32 tiles. The 16-tile test list is scored once after that.

Floor500 uses 24 training images. YOLOv8n from scratch, YOLOv8n from COCO, and YOLO11n from COCO each train for 1 epoch.

The domain-shift test maps CAD `single door` to door and CAD `window` to window, then scores both models with the same AP50 on the Floor500 test images. Zone is only scored for the Floor500 model.

- H5. The CAD door and window detector loses a large amount of AP on hand-drawn plans.
"""
        ),
        new_code_cell(BOOT + """
from pathlib import Path
from IPython.display import Image, Markdown, display
import pandas as pd
from src.train import run_final_architecture, run_floor500, best_floor500, export_best
from src.domain_shift import run_domain_shift
from src.findings import domain_text

architecture = run_final_architecture()
print("architecture", architecture["run_name"], architecture.get("map50_95"), "test", architecture.get("test", {}).get("map50_95"))
print("choices", architecture.get("architecture_choice"), architecture.get("finetune_choice"), architecture.get("balance_mode"))
print("export", architecture.get("export"))

floor = run_floor500()
fl = pd.DataFrame(floor)
cols = [c for c in ["run_name", "status", "map50", "map50_95", "macro_map50_95", "precision", "recall", "minutes"] if c in fl.columns]
display(fl[cols])
winner = best_floor500(floor)
floor_export = export_best(Path(winner["best_pt"]), "floor500_best")
print("floor500 export", floor_export)

report = run_domain_shift()
display(Markdown(domain_text(report)))
display(Image(filename=str(ROOT / "results" / "figures" / "domain_shift.png")))
"""),
    ],
)

write(
    "05_personalized_corrections.ipynb",
    [
        new_markdown_cell(
            """# 05. Simulated user corrections

The website will let a user replace a wrong class with another class from the list. This notebook simulates that action on the Architecture test plans. Ground truth supplies the class the user would pick. Only high-confidence detections with the wrong class are corrections; a missed object is not a class switch.

Two update methods:

- Fine-tune the detection head for 1 epoch at learning rate `1e-4` with the backbone frozen. Each correction image is labeled with only the corrected box. The same run is repeated with a replay set of five original training images per corrected image.
- Keep the weights fixed and store a class prototype: the pooled SPPF feature of the corrected crop. At inference, a detection whose crop is close enough in cosine similarity takes the prototype's class. The threshold is chosen on a held-out slice of corrections.

The curve uses 10, 30, and 60 corrections when that many mistakes exist. Fix rate is the fraction of those objects whose matched detection now has the corrected class. Validation mAP is the untouched Architecture validation split, which measures forgetting.

- H6. Replay forgets less than fine-tuning on corrections alone. The prototype fixes some corrections without changing the base weights.
"""
        ),
        new_code_cell(BOOT + """
from IPython.display import Image, Markdown, display
import pandas as pd
from src.personalize import run_personalization
from src.findings import personalization_text

report = run_personalization()
display(pd.DataFrame(report["runs"]))
display(Markdown(personalization_text(report)))
display(Image(filename=str(ROOT / "results" / "figures" / "personalization.png")))
"""),
    ],
)
