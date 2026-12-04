"""Summarize public-safe cached RUOD experiment 2 metrics and draw discrete FROC points."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "ordinary_qat": "Ordinary QAT",
    "generic_rank_qat": "Generic hard-example ranking",
    "diagnostic_rank_qat": "G1 diagnostic pair ranking",
}
SEEDS = (711, 712, 713)


def show_num(x):
    return "n/a" if x is None else f"{100*x:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    a = p.parse_args()
    data = json.loads(a.metrics.read_text(encoding="utf-8"))
    models = data["models"]
    assert set(models) == {"yolov8n", "yolo11n"}
    out = a.metrics.parent
    table_columns = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                     "AR_small100", "AR_medium100", "AR_large100")
    lines = [
        "# Frozen RUOD checkpoint replay: standard metrics and FP budgets",
        "",
        "CPU replay of all 18 original simulated-W8A8 QAT checkpoints and both FP32 references. "
        "This is the 1,850-image internal RUOD-R split, not external COCO. No new inference, "
        "checkpoint selection, or training occurred.",
        "",
        "## Detector and metric scope",
        "",
        "Caches contain class-aware NMS output (IoU 0.70, confidence floor 0.001, global decoder "
        "max_det 1,000). Use COCOeval 2.0.11 in bbox mode with original-image annotation-box area, "
        "no crowd flags, default IoU sweep and maxDets. COCOeval's maxDets limits predictions per "
        "image-category when evaluating with categories. Values below this cache floor were never "
        "saved; the AP/AR table describes cached detections and cannot establish lower-floor invariance.",
        "",
        "| Architecture | Maximum cached detections/image | Runs with any decoder cap hits | "
        "Runs with image-category groups above COCOeval maxDets=100 | Minimum cached score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model, v in models.items():
        caps = [run["cached_decoder_audit"] for run in v["runs"].values()]
        lines.append(f"| {model} | {max(c['max_detections_per_image'] for c in caps)} | "
                     f"{sum(c['images_at_decoder_cap'] > 0 for c in caps)} | "
                     f"{sum(c['image_category_pairs_above_cocoeval_100_det_limit'] > 0 for c in caps)} | "
                     f"{min(c['min_score'] for c in caps):.7f} |")
    lines += [
        "",
        "## AP and AR",
        "",
        "Values are percentage points; QAT rows average three fixed seeds (not an ensemble). "
        "AR by size uses maxDets=100. The JSON records each seed, all 12 COCOeval metrics "
        "and diagnostic-minus-baseline differences.",
        "",
        "| Architecture | Arm | " + " | ".join(table_columns) + " |",
        "| --- | --- |" + " ---: |"*len(table_columns),
    ]
    for model, v in models.items():
        for arm, title in [("fp32", "FP32 reference"), *NAMES.items()]:
            runs = [v["runs"][arm]] if arm == "fp32" else [v["runs"][f"{s}_{arm}"] for s in SEEDS]
            values = [[r["AP_AR"][metric] for r in runs] for metric in table_columns]
            row = [show_num(mean(vals)) if all(x is not None for x in vals) else "n/a" for vals in values]
            lines.append(f"| {model} | {title} | " + " | ".join(row) + " |")
    lines += [
        "",
        "## Recall with exactly matched false positives",
        "",
        "Per-model points use the largest common attainable number of false positives at or below "
        "each requested budget; confidence ties are not split. Original one-to-one, same-class IoU "
        "0.50 matching is retained, and the 4 FP/image main point reproduces the prior report. "
        "Original annotation box area <= 1,024 px² defines small targets for this analysis. "
        "Unlike the AP/AR metrics, this matching is the historical per-object rule.",
        "",
        "| Architecture | Nominal FP/image | Actual FP count | Diagnostic minus ordinary, small hits (seeds 711/712/713) | "
        "Diagnostic minus ordinary, all hits | Diagnostic minus generic, small hits |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for model, v in models.items():
        for k, count in v["max_common_fp_counts"].items():
            q = v["diagnostic_minus_baselines"]
            def ds(arm, field):
                return "/".join(f"{s['matched_test'][k][field]:+d}" for s in q[arm])
            lines.append(f"| {model} | {k} | {count:,} | {ds('ordinary_qat','small_hits')} | "
                         f"{ds('ordinary_qat','hits')} | {ds('generic_rank_qat','small_hits')} |")
    lines += ["",
        "Threshold transfer is a separate comparison: calibrate cutoffs on 200 other images, "
        "then report the realized false-positive rate and recall on the internal test images. "
        "These transferred test rates are not controlled to be equal. JSON records all per-seed rates.",
        "",
        "## Reproduction",
        "",
        "`evaluate_cached_metrics.py` reads the frozen original project adapter and private cache. "
        "The aggregate JSON includes no images, weights, per-target identifiers, or local paths. "
        "`plot_cached_metrics.py` can recreate the sampled operating-point figures from the aggregate JSON alone.",
        "",
        "Canonical metric implementation: [COCO API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py).",
    ]
    (out/"METRICS_2026_12_04.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    colors = {"ordinary_qat": "#39709d", "generic_rank_qat": "#98604b", "diagnostic_rank_qat": "#19766e"}
    for split in ("matched_test", "transferred_test"):
        fig, axes = plt.subplots(nrows=2, ncols=2, sharey="row", figsize=(9.1, 6.1))
        for col, (model, v) in enumerate(models.items()):
            for row, metric in enumerate(("small_recall", "recall")):
                ax = axes[row, col]
                for arm, title in NAMES.items():
                    runs = [v["runs"][f"{s}_{arm}"][split] for s in SEEDS]
                    for seed_run in runs:
                        ax.plot([p["fp_per_image"] for p in seed_run.values()],
                                [100*p[metric] for p in seed_run.values()],
                                color=colors[arm], linewidth=.8, alpha=.26)
                    if split == "matched_test":
                        ax.plot([runs[0][k]["fp_per_image"] for k in ("2", "4", "6")],
                                [100*mean(r[k][metric] for r in runs) for k in ("2", "4", "6")],
                                "o-", linewidth=1.7, color=colors[arm], label=title)
                    else:
                        for i, run in enumerate(runs):
                            ax.scatter([p["fp_per_image"] for p in run.values()],
                                       [100*p[metric] for p in run.values()],
                                       s=17, color=colors[arm], label=title if i==0 else None)
                if row == 0:
                    ax.set_title(model)
                else:
                    ax.set_xlabel("Observed false positives / image")
                if col == 0:
                    ax.set_ylabel(("Small-object recall" if row == 0 else "All-object recall")+" (%)")
                ax.grid(alpha=.22)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .91))
        fig.savefig(out / f"{split}_froc_points.svg", bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()