"""Recompute bbox AP/AR and score-tie-safe operating points on frozen RUOD QAT caches.

Requires the original QAT experiment's read-only screen.py adapter and cache, NumPy,
and pycocotools==2.0.11. Does not evaluate checkpoint code or run model inference.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import sys
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster as COCOeval

SEEDS = (711, 712, 713)
ARMS = ("ordinary_qat", "generic_rank_qat", "diagnostic_rank_qat")
FP_RATES = (2, 4, 6)
METRICS = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100", "AR_small100", "AR_medium100", "AR_large100",
)


def save_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def xywh(box):
    x1, y1, x2, y2 = (float(x) for x in box)
    if x1 > x2 or y1 > y2:
        raise ValueError("Reversed box")
    return [x1, y1, x2-x1, y2-y1]


def build_ground_truth(meta):
    images = []
    anns = []
    for index, ((h, w), labels) in enumerate(meta, start=1):
        images.append({"id": index, "width": int(w), "height": int(h)})
        for label in labels:
            b = xywh(label.box)
            anns.append({"id": len(anns)+1, "image_id": index, "bbox": b,
                         "category_id": int(label.class_id)+1,
                         "area": b[2]*b[3], "iscrowd": 0})
    cats = [{"id": i+1, "name": f"class_{i}"} for i in range(10)]
    assert {x["category_id"] for x in anns} == set(range(1, 11))
    gt = COCO()
    gt.dataset = {"info": {}, "images": images, "annotations": anns, "categories": cats}
    gt.createIndex()
    return gt


def eval_coco(gt, pred):
    detections = []
    for index, rows in enumerate(pred, start=1):
        # Exactly the stable top 100 per category applied by default COCOeval.
        order = np.argsort(-rows[:, 4], kind="stable")
        ranked = rows[order]
        keep = np.zeros(len(ranked), dtype=bool)
        for kind in np.unique(ranked[:, 5]):
            keep[np.flatnonzero(ranked[:, 5] == kind)[:100]] = True
        for row in ranked[keep]:
            detections.append({"image_id": index, "bbox": xywh(row[:4]),
                               "score": float(row[4]), "category_id": int(row[5])+1})
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(detections)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    assert len(ev.stats) == len(METRICS)
    assert ((ev.stats >= -1) & (ev.stats <= 1)).all()
    return {name: None if value == -1 else float(value)
            for name, value in zip(METRICS, ev.stats, strict=True)}


def check_cache(rows, floor, cap):
    merged = np.concatenate(rows, axis=0)
    assert len(merged) and np.isfinite(merged).all()
    if (merged[:, 4] < floor - 1e-9).any() or (merged[:, 4] > 1).any():
        raise ValueError("Scores outside cached decoder bounds")
    if not (np.array_equal(merged[:, 5], merged[:, 5].astype(int))
            and np.all((merged[:, 5] >= 0) & (merged[:, 5] < 10))):
        raise ValueError("Prediction category outside RUOD label space")
    if (merged[:, 2] < merged[:, 0]).any() or (merged[:, 3] < merged[:, 1]).any():
        raise ValueError("Invalid cached geometry")
    lengths = np.array([len(a) for a in rows])
    assert lengths.max() <= cap
    per_image_category = np.concatenate(
        [np.bincount(a[:, 5].astype(int), minlength=10) for a in rows])
    return {
        "detections": int(len(merged)), "min_score": float(merged[:, 4].min()),
        "predictions_below_0_002": int((merged[:, 4] < .002).sum()),
        "max_detections_per_image": int(lengths.max()),
        "images_at_decoder_cap": int((lengths == cap).sum()),
        "max_detections_per_image_category": int(per_image_category.max()),
        "image_category_pairs_above_cocoeval_100_det_limit": int((per_image_category > 100).sum()),
    }


def curve_at_relevant_scores(r, arrays, truths, extra_min_score=None):
    # A prefix of (number of targets + maximum FP budget + 1) detections
    # must already exceed the largest FP cap, regardless of matching results.
    # Include its complete tied-score group. Also preserve any lower transferred
    # cutoff supplied by the genuinely separate threshold split.
    number = sum(len(labels) for _, labels in truths) + max(FP_RATES)*len(truths) + 1
    flat = np.concatenate([row[:, 4] for row in arrays])
    cutoff = float(np.partition(flat, -number)[-number]) if len(flat) >= number else -np.inf
    if extra_min_score is not None:
        cutoff = min(cutoff, extra_min_score)
    result = r.curve_predictions([row[row[:, 4] >= cutoff] for row in arrays], truths)
    assert result[2].fp[-1] > max(FP_RATES)*len(truths)
    return result


def best_common_fp(curve_fps, image_count):
    common = np.arange(max(FP_RATES)*image_count + 1, dtype=np.int64)
    for fp in curve_fps:
        common = np.intersect1d(common, np.unique(fp[fp <= common[-1]]), assume_unique=True)
        if not len(common):
            raise ValueError("No common score-tie-preserving false-positive count")
    return {str(rate): int(common[common <= rate*image_count].max()) for rate in FP_RATES}


def rate_result(p, mask, small, images):
    total_hits = int(mask.sum())
    small_hits = int((small & mask).sum())
    assert total_hits == p["hits"]
    return {**p, "images": images, "fp_per_image": p["fp"] / images,
            "small_hits": small_hits, "non_small_hits": total_hits - small_hits,
            "recall": total_hits / len(mask),
            "small_recall": small_hits / int(small.sum()),
            "non_small_recall": (total_hits-small_hits) / int((~small).sum())}


def lookup_floor(r):
    p = r.PLAN
    cfg = {"confidence_floor": float(p["diagnostic_conf"]),
           "nms_iou": float(p["nms_iou"]), "max_detections_per_image": int(p["max_det"])}
    if cfg != {"confidence_floor": .001, "nms_iou": .7, "max_detections_per_image": 1000}:
        raise ValueError("Current cache decoder plan doesn't match frozen evaluation")
    return cfg


def one_model(args, r, name, gt, tm, hm, small, cfg):
    n, hn = len(tm), len(hm)
    folder = args.experiment / "eval_predictions" / name
    keys = ["fp32"] + [f"{seed}_{arm}" for seed in SEEDS for arm in ARMS]
    test_cache = {}
    results = {}
    threshold_points = {}
    for key in keys:
        if key != "fp32":
            th = r.read_predictions(folder / (key+"_threshold"), hn)
            ss, ee, cc = curve_at_relevant_scores(r, th, hm)
            threshold_points[key] = {rate: r.evaluate_at(cc, ss, ee, hm, rate)[0] for rate in FP_RATES}
        a = r.read_predictions(folder / (key+"_test"), n)
        lowest_transferred_cutoff = min((p["cut"] for p in threshold_points.get(key, {}).values()), default=None)
        test_cache[key] = curve_at_relevant_scores(r, a, tm, lowest_transferred_cutoff)
        results[key] = {"cached_decoder_audit": check_cache(a, cfg["confidence_floor"], cfg["max_detections_per_image"]),
                        "AP_AR": eval_coco(gt, a)}
        if name == "yolov8n" and key == "fp32":
            # Original pycocotools 2.0.11 audit on the same entire data and cache.
            standard = [0.41377902679653106,0.6159470957061258,0.4364287137799784,
                        0.08697788516211305,0.3085714465746286,0.521415090779156,
                        0.20703093060269334,0.45310175231352473,0.5532130561847012,
                        0.27556026726514976,0.4879392544043448,0.6540841924121074]
            observed = list(results[key]["AP_AR"].values())
            assert np.allclose(standard, observed, atol=1e-9, rtol=0), (standard, observed)
            print("CANONICAL_AP_AR_CHECK_PASSED", flush=True)
        print("COCO_COMPLETE", name, key, results[key], flush=True)
    common = best_common_fp([run[2].fp for run in test_cache.values()], n)
    expected4 = {"yolov8n": 7400, "yolo11n": 7398}[name]
    assert common["4"] == expected4, (name, expected4, common)
    previous_file = "eval_results.json" if name == "yolov8n" else "eval_tie_aligned_results.json"
    previous = r.read(args.experiment / "training" / name / previous_file)
    for key, (s, e, c) in test_cache.items():
        item = results[key]
        item["matched_test"] = {}
        for rate_text, b in common.items():
            rate = int(rate_text)
            cut, _, count = c.point(b)
            assert cut is not None and count == b and cut > cfg["confidence_floor"]
            point, mask = r.evaluate_at(c, s, e, tm, rate, cut)
            item["matched_test"][rate_text] = rate_result(point, mask, small, n)
            if rate == 4:
                baseline = previous["fp32_point"] if key == "fp32" else previous["runs"][key]["matched"]
                expected_small = previous["fp32_matched_small"] if key == "fp32" else baseline["small"]
                assert (point["fp"], point["hits"], int((small & mask).sum())) == (
                    baseline["fp"], baseline["hits"], expected_small), (name, key)
        if key != "fp32":
            item["transferred_test"] = {}
            for rate in FP_RATES:
                tuned = threshold_points[key][rate]
                assert tuned["cut"] is not None and tuned["cut"] > cfg["confidence_floor"]
                point, m = r.evaluate_at(c, s, e, tm, rate, tuned["cut"])
                item["transferred_test"][str(rate)] = {
                    "threshold_split_fp_per_image": tuned["fp"]/hn,
                    **rate_result(point, m, small, n)
                }
            p4 = item["transferred_test"]["4"]
            assert (p4["fp"], p4["hits"], p4["small_hits"]) == tuple(
                previous["runs"][key]["transferred"][i] for i in ("fp", "hits", "small")), (name, key)
        print("FP_COMPLETE", name, key, [(k,p["fp"],p["small_hits"]) for k,p in item["matched_test"].items()], flush=True)
    deltas = {}
    for arm in ARMS[:2]:
        deltas[arm] = []
        for seed in SEEDS:
            q, b = (results[f"{seed}_{a}"] for a in (ARMS[-1], arm))
            def delta(x, y, fields):
                return {k: None if None in (x[k], y[k]) else x[k] - y[k] for k in fields}
            deltas[arm].append({"seed": seed,
                "AP_AR": delta(q["AP_AR"], b["AP_AR"], METRICS),
                "matched_test": {k: delta(q["matched_test"][k], b["matched_test"][k],
                                         ("hits", "small_hits", "non_small_hits", "recall", "small_recall"))
                                 for k in common},
                "transferred_test": {k: delta(q["transferred_test"][k], b["transferred_test"][k],
                                             ("hits", "small_hits", "non_small_hits", "fp_per_image"))
                                     for k in common}})
    return {"max_common_fp_counts": common, "runs": results, "diagnostic_minus_baselines": deltas}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("yolov8n", "yolo11n", "both"), default="both")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.experiment.resolve()))
    import screen
    r = screen.r
    assert Path(r.OUTPUT) == args.experiment.resolve()
    r.OUTPUT = args.output.resolve().parent
    cfg = lookup_floor(r)
    roles = r.load_roles()
    tm, hm = (r.image_info(roles[k]) for k in ("test", "threshold"))
    gt = build_ground_truth(tm)
    small = np.array([r.small(g) for _, labels in tm for g in labels], dtype=bool)
    assert (len(tm), len(hm), len(small), int(small.sum())) == (1850, 200, 23741, 6587)
    report = {
        "scope": "Frozen internal RUOD-R result replay, simulated W8A8; cached predictions only; no training, fresh inference, or external data.",
        "test_images": len(tm), "threshold_images": len(hm),
        "annotations": len(small), "small_annotations_FROC": int(small.sum()),
        "faster_coco_eval_version": importlib.metadata.version("faster-coco-eval"),
        "decoder": cfg,
        "ap_protocol": {
            "dataset_area": "Original image annotation bbox area; no masks; no crowd or ignore markings in the YOLO-format reference.",
            "metric_scale": "Fractions in [0,1]; multiply by 100 for AP/AR points.",
            "iou_thresholds": [round(.5+.05*x,2) for x in range(10)],
            "recall_points": 101, "maxDets": [1, 10, 100],
            "COCOeval_area_ranges_px2": {"small": [0, 1024], "medium": [1024, 9216], "large": [9216, 10000000000]},
            "area_note": "COCOeval inclusive endpoints; not a partition for boundary-sized boxes.",
            "caveat": "AP/AR only over predictions above the historical cache floor; no claim of below-floor robustness."
        },
        "fp_protocol": {
            "target_fp_per_image": FP_RATES,
            "rule": "Reuse historical same-class IoU 0.50 one-to-one instance matching; no score ties split.",
            "matched_test": "Largest exactly attainable common FP count at or below each nominal cap across all nine QAT runs and FP32 within model.",
            "transferred_test": "Select threshold independently per run on the frozen 200-image threshold split, then transfer to 1850 test images; actual test FP differ.",
            "area_rule": "FROC small if original image bbox area <= 1024 px2; non-small complement.",
            "check": "All historical 4 FP/image matches and all historical threshold transfers must reproduce in hit, small-hit, FP counts."
        },
        "models": {},
    }
    names = ("yolov8n", "yolo11n") if args.model == "both" else (args.model,)
    for name in names:
        report["models"][name] = one_model(args, r, name, gt, tm, hm, small, cfg)
        save_json(args.output.with_name(args.output.stem + f"_{name}.partial.json"), report)
    save_json(args.output, report)
    print("METRICS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()