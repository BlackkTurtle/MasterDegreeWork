"""Turn saved metrics into short thesis paragraphs."""

from __future__ import annotations


def _fmt(row: dict, key: str) -> str:
    value = row.get(key)
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def comparison_text(rows: list[dict]) -> str:
    ok = [row for row in rows if row.get("status") == "success"]
    by_name = {row["run_name"]: row for row in ok}
    lines = ["## Results", ""]
    lines.append(
        "Every eligible run uses the short labeled slice written in results/fast_schedule.json: "
        "32 Architecture training tiles, 16 validation tiles, and 1 epoch. "
        "The RT-DETR run is 1 epoch at 320 px and is not a candidate for the final model. "
        "The full plan split is still on disk for a later longer training."
    )
    lines.append("")
    for row in rows:
        if row.get("status") != "success":
            lines.append(f"- `{row['run_name']}` did not finish. {'; '.join(row.get('notes') or [])}")
            continue
        lines.append(
            f"- `{row['run_name']}`: mAP50 {_fmt(row, 'map50')}, mAP50-95 {_fmt(row, 'map50_95')}, "
            f"macro mAP50-95 {_fmt(row, 'macro_map50_95')}, precision {_fmt(row, 'precision')}, "
            f"recall {_fmt(row, 'recall')}, { _fmt(row, 'minutes')} min, batch {row.get('batch')}, "
            f"{row.get('params')} parameters, {_fmt(row, 'inference_ms')} ms/image."
        )
    scratch = by_name.get("cmp_yolov8n_scratch")
    coco = by_name.get("cmp_yolov8n_coco")
    y11 = by_name.get("cmp_yolo11n_coco")
    lines.append("")
    if scratch and coco:
        delta = coco["macro_map50_95"] - scratch["macro_map50_95"]
        verdict = "supported" if delta > 0.01 else "not supported" if delta < -0.01 else "too close to call"
        lines.append(
            f"H1 is {verdict}. COCO initialization changed YOLOv8n macro mAP50-95 by {delta:+.3f} "
            f"({scratch['macro_map50_95']:.3f} from scratch, {coco['macro_map50_95']:.3f} from COCO) "
            "on CAD tiles, which are line drawings rather than photographs."
        )
    if coco and y11:
        delta = y11["macro_map50_95"] - coco["macro_map50_95"]
        verdict = "supported" if delta >= -0.01 else "not supported"
        lines.append(
            f"H2 is {verdict}. YOLO11n macro mAP50-95 is {y11['macro_map50_95']:.3f} against "
            f"YOLOv8n at {coco['macro_map50_95']:.3f} ({delta:+.3f}), with inference "
            f"{_fmt(y11, 'inference_ms')} ms versus {_fmt(coco, 'inference_ms')} ms."
        )
    eligible = [row for row in ok if row["run_name"] != "cmp_rtdetr_l_smoke"]
    if eligible:
        winner = max(eligible, key=lambda row: row["macro_map50_95"])
        lines.append(
            f"The final architecture is `{winner['run_name']}` because it has the highest macro mAP50-95 "
            "among these short runs."
        )
    return "\n".join(lines)


def finetune_text(rows: list[dict]) -> str:
    ok = [row for row in rows if row.get("status") == "success"]
    lines = ["## Results", ""]
    lines.append("These runs use the better nano model from the comparison. The full-network default learning rate is that comparison run, not a second training.")
    lines.append("")
    for row in ok:
        lines.append(
            f"- `{row['run_name']}` ({row.get('setting', row.get('freeze'))}): macro mAP50-95 {_fmt(row, 'macro_map50_95')}, "
            f"mAP50-95 {_fmt(row, 'map50_95')}, mAP50 {_fmt(row, 'map50')}, {_fmt(row, 'minutes')} min."
        )
    if ok:
        winner = max(ok, key=lambda row: row["macro_map50_95"])
        frozen = next((row for row in ok if row["run_name"] == "ft_frozen_backbone"), None)
        full = next((row for row in ok if row.get("setting") == "full_default_lr" or row["run_name"] in {"cmp_yolov8n_coco", "cmp_yolo11n_coco", "cmp_yolov8n_scratch"}), None)
        lines.append("")
        if frozen and full:
            delta = full["macro_map50_95"] - frozen["macro_map50_95"]
            verdict = "supported" if delta > 0.01 else "not supported" if delta < -0.01 else "too close to call"
            lines.append(
                f"H3 is {verdict}. Full-network training macro mAP50-95 is {full['macro_map50_95']:.3f} and the frozen backbone is "
                f"{frozen['macro_map50_95']:.3f} ({delta:+.3f}). `freeze=10` holds the first ten layers, which is the backbone through SPPF. "
                "On YOLO11 the following C2PSA layer stays trainable."
            )
        lines.append(f"The fine-tune setting used for balancing is `{winner['run_name']}`.")
    return "\n".join(lines)


def balance_text(rows: list[dict]) -> str:
    ok = [row for row in rows if row.get("status") == "success"]
    lines = ["## Results", ""]
    lines.append(
        "Rare classes are refrigerator, chair, bath, half-height cabinet, and escalator. "
        "Images that contain them are repeated until their image count approaches the median frequent class, with at most 8 repeats. "
        "The cap keeps empty tiles at 10% of the training list. The raw Architecture set is about 26% empty."
    )
    lines.append("")
    for row in ok:
        lines.append(
            f"- `{row.get('balance', row['run_name'])}`: macro mAP50-95 {_fmt(row, 'macro_map50_95')}, "
            f"overall mAP50-95 {_fmt(row, 'map50_95')}, mAP50 {_fmt(row, 'map50')}."
        )
    if ok:
        winner = max(ok, key=lambda row: row["macro_map50_95"])
        base = next((row for row in ok if row.get("balance") == "none"), None)
        lines.append("")
        if base:
            delta_macro = winner["macro_map50_95"] - base["macro_map50_95"]
            delta_map = winner["map50_95"] - base["map50_95"]
            lines.append(
                f"H4: the selected balance `{winner.get('balance')}` changes macro mAP50-95 by {delta_macro:+.3f} "
                f"and overall mAP50-95 by {delta_map:+.3f} relative to no rebalancing. "
                "The recipe is chosen by macro mAP so a gain on rare classes is not hidden by doors and windows."
            )
    return "\n".join(lines)


def domain_text(report: dict) -> str:
    cad = report["cad_on_floor500"]
    native = report["floor500_on_floor500"]
    drop = report.get("drop")
    verdict = "supported" if drop is not None and drop > 0.05 else "not supported" if drop is not None else "unavailable"
    return "\n".join(
        [
            "## Results",
            "",
            f"H5 is {verdict}. On the Floor500 test set, door AP50 is {native.get('door')} for the hand-drawn model and {cad.get('door')} for the CAD model. "
            f"Window AP50 is {native.get('window')} versus {cad.get('window')}. "
            f"The mean of those two scores drops by {drop} when the CAD model is used. "
            f"Zone AP50 exists only for the Floor500 model: {native.get('zone')}.",
            "",
            report.get("note", ""),
        ]
    )


def personalization_text(report: dict) -> str:
    lines = ["## Results", "", report.get("protocol", ""), ""]
    lines.append(
        f"The base model validation mAP50-95 is {report['base_val_map50_95']:.3f}. "
        f"Its fix rate on the correction pool, before any update, is {report.get('base_fix_rate_on_curve')}."
    )
    lines.append("")
    for row in report["runs"]:
        lines.append(
            f"- {row['method']} k={row['k']}: corrected fix rate {row['fix_rate_corrected']:.3f}, "
            f"held-out tune fix rate {row['fix_rate_tune']:.3f}, "
            f"val mAP50-95 {row['val_map50_95']:.3f}."
        )
    lines.append("")
    lines.append(
        "H6 compares fine-tuning with replay against fine-tuning without replay, and against the prototype override. "
        "Replay should keep validation mAP closer to the base model. The prototype cannot change validation mAP because the weights stay frozen; "
        "its value is the fix rate it gets from stored crop features alone."
    )
    return "\n".join(lines)
