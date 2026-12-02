"""Fit RUOD-R thresholds on development data and diagnose holdout miss reasons."""

import argparse
from collections import Counter
import contextlib
from dataclasses import dataclass
import io
from pathlib import Path
import sys

import cv2
import numpy as np

from run_yolov8_ruod_quant import (BLOCK_SIZE, EARLY, OUTPUT, PAIR, ROOT, STAGE, checked_inputs,
                                  gate0, read, validate_split)
from gate0_budget_matching import build_edges, fit_budget_thresholds, matched_indices
from run_strong_calibration_development import atomic_json, coco_score, sha

# This runtime supplies the COCO extension. The trained model's packages retain precedence.
sys.path.append(str(STAGE / "artifacts/20261103_strong_calibration_development/runtime"))
from pycocotools.coco import COCO


def dataset(rows, root):
    images, truths, annotations, identities = [], [], [], []
    for idx, row in enumerate(rows, 1):
        path = Path(row["path"])
        bgr = cv2.imread(str(path))
        truth = gate0.read_ground_truths(path, root, "val", bgr)
        truths.append(truth)
        height, width = bgr.shape[:2]
        images.append({"id": idx, "file_name": path.name, "height": height, "width": width})
        for obj in truth:
            x1, y1, x2, y2 = obj.box
            annotations.append({"id": len(annotations) + 1, "image_id": idx, "category_id": obj.class_id,
                                "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1), "iscrowd": 0})
            identities.append(obj.target_id)
    if len(identities) != len(set(identities)):
        raise ValueError("Ground-truth IDs must be unique within each split")
    coco = COCO()
    coco.dataset = {"info": {}, "images": images, "annotations": annotations,
                    "categories": [{"id": i, "name": str(i)} for i in range(10)]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return truths, np.asarray(identities), coco


@dataclass
class Outcome:
    threshold: float | None
    hits: np.ndarray
    counts: np.ndarray


def score_predictions(folder, truths, coco, plan, rates, transferred):
    scores, edges, all_best, coco_detections = [], [], [], []
    for start in range(0, len(truths), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, len(truths))
        with np.load(folder / f"images_{start:04d}_{stop:04d}.npz", allow_pickle=False) as archive:
            offsets, matrix = archive["offsets"], archive["xyxy_score_class"]
        if (len(offsets) != stop-start+1 or offsets[0] != 0 or offsets[-1] != len(matrix)
                or np.any(np.diff(offsets) < 0) or np.any(np.diff(offsets) > plan["max_det"])
                or matrix.ndim != 2 or matrix.shape[1] != 6 or not np.isfinite(matrix).all()):
            raise ValueError(f"Invalid prediction block in {folder}")
        for local in range(stop-start):
            index = start + local
            data = matrix[offsets[local]:offsets[local+1]]
            if (np.any(data[:, 4] < plan["diagnostic_conf"]) or np.any(data[:, 4] > 1)
                    or np.any(data[:, 5] < 0) or np.any(data[:, 5] >= 10)
                    or np.any(data[:, 5] != data[:, 5].astype(int))
                    or np.any(data[:, 2:4] < data[:, :2])):
                raise ValueError(f"Invalid class, confidence, or box in {folder}")
            found = [{"image_id": index + 1, "category_id": int(c), "score": s, "bbox": [x, y, w-x, h-y]}
                     for x, y, w, h, s, c in data.tolist()]
            image_edges = build_edges(truths[index], found, plan["match_iou"])
            edges.append(image_edges)
            scores.append(data[:, 4].copy())
            best = np.full(len(truths[index]), np.nan)
            for _, score, target, _ in image_edges:
                if np.isnan(best[target]) or score > best[target]:
                    best[target] = score
            all_best.extend(best)
            # COCOeval keeps the first 100 per class per image after a stable score sort.
            # Truncate here to keep memory bounded on the laptop.
            per_class = Counter()
            for det in sorted(found, key=lambda item: -item["score"]):
                category = det["category_id"]
                if per_class[category] < 100:
                    coco_detections.append(det)
                    per_class[category] += 1
            if local in (0, stop-start-1):
                original = [gate0.Detection(int(c), s, (x, y, w, h)) for x, y, w, h, s, c in data.tolist()]
                anchor = gate0.match_targets(truths[index], original, plan["confidence"], plan["match_iou"])
                if matched_indices(image_edges, plan["confidence"]) != {i for i, row in enumerate(anchor) if row["matched"]}:
                    raise ValueError(f"Anchor replay disagrees with original matcher for {folder}, image {index}")
    if not coco_detections:
        raise ValueError(f"No detections for {folder}")
    ap = coco_score(coco, coco_detections, folder)
    del coco_detections
    fitted = {}
    if transferred is None:
        fitted = fit_budget_thresholds(scores, edges, [r*len(truths) for r in rates])
        thresholds = {str(r): fitted[r*len(truths)][0] for r in rates}
    else:
        thresholds = dict(transferred)
    thresholds["common"] = plan["confidence"]
    results = {}
    for level, cut in thresholds.items():
        threshold = float("inf") if cut is None else cut
        masks, counts = [], []
        for gt, values, candidates in zip(truths, scores, edges, strict=True):
            hits = matched_indices(candidates, threshold)
            masks.extend(i in hits for i in range(len(gt)))
            counts.append([len(hits), int(np.count_nonzero(values >= threshold))-len(hits)])
        outcome = Outcome(cut, np.asarray(masks, dtype=bool), np.asarray(counts, dtype=int))
        if fitted and level != "common" and int(outcome.counts[:, 1].sum()) != fitted[int(level)*len(truths)][1]:
            raise ValueError("Development FP replay mismatch")
        results[level] = outcome
    return ap, np.asarray(all_best), results


def direction_cases(indices, best_missing, best_present, cutoff, target_ids):
    cases = []
    for idx in indices:
        value = best_missing[idx]
        if np.isnan(value):
            reason = "no_matching_post_nms_candidate"
        elif cutoff is None or value < cutoff:
            reason = "score_below_threshold"
        else:
            reason = "one_to_one_assignment"
        cases.append({"target_id": str(target_ids[idx]), "reason": reason,
                      "best_matching_score_missing": None if np.isnan(value) else float(value),
                      "best_matching_score_present": float(best_present[idx])})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "holdout"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUTPUT / ("smoke" if args.smoke else "evaluation")
    config = read(out / "contract.json")
    contract_hash = sha(out / "contract.json")
    marker = read(out / f"{args.split}_inference_completed.json")
    plan, manifest, _, _, _ = checked_inputs()
    rows = manifest[args.split][:3] if args.smoke else manifest[args.split]
    validate_split(rows, Path(manifest["source"]))
    n_draws = 1 if args.smoke else len(plan["calibration_seeds"])
    if marker != {"images": len(rows), "draws": n_draws, "contract_sha256": contract_hash}:
        raise ValueError("Missing or inconsistent inference completion record")
    threshold_path = out / "development_thresholds.json"
    lock = read(threshold_path) if args.split == "holdout" else None
    if lock is not None and lock["contract_sha256"] != contract_hash:
        raise ValueError("Threshold lock and inference contract disagree")
    truths, ids, coco = dataset(rows, Path(manifest["source"]))
    small = np.asarray([ann["area"] <= 1024 for ann in coco.dataset["annotations"]])
    rates = plan["fp_budget_per_image"]
    arms = list(config["arms"])
    comparisons = [(EARLY, "Q"), (PAIR, EARLY), (PAIR, "stem_FP16"), (EARLY, "stem_FP16")]
    scores, changes, thresholds = [], [], {}
    reference = None
    for draw in range(n_draws):
        outcomes, best = {}, {}
        thresholds[str(draw)] = {}
        for arm in arms:
            folder = out / ("reference" if arm == "FP32" else f"draw{draw}") / args.split / arm
            transferred = lock["thresholds"][str(draw)][arm] if lock else None
            if arm == "FP32" and reference is not None:
                ap, best[arm], outcomes[arm] = reference
            else:
                ap, best[arm], outcomes[arm] = score_predictions(folder, truths, coco, plan, rates, transferred)
                if arm == "FP32":
                    reference = ap, best[arm], outcomes[arm]
            thresholds[str(draw)][arm] = {key: entry.threshold for key, entry in outcomes[arm].items() if key != "common"}
            for level, result in outcomes[arm].items():
                if lock and level != "common" and result.threshold != transferred[level]:
                    raise ValueError("Holdout threshold changed")
                scores.append({"draw": draw, "arm": arm, "level": level, "threshold": result.threshold,
                               "hits": int(result.hits.sum()), "fp": int(result.counts[:, 1].sum()),
                               "small_hits": int((result.hits & small).sum()), "per_image_tp_fp": result.counts.tolist(),
                               **ap})
        for new, old in comparisons:
            for level in outcomes[old]:
                new_at, old_at = outcomes[new][level], outcomes[old][level]
                only_new = np.flatnonzero(new_at.hits & ~old_at.hits)
                only_old = np.flatnonzero(old_at.hits & ~new_at.hits)
                changes.append({"draw": draw, "candidate": new, "baseline": old, "level": level,
                                "candidate_only": direction_cases(only_new, best[old], best[new], old_at.threshold, ids),
                                "baseline_only": direction_cases(only_old, best[new], best[old], new_at.threshold, ids)})
        print(f"Scored {args.split} draw {draw + 1}/{n_draws}", flush=True)
    payload = {"contract_sha256": contract_hash, "images": [im["file_name"] for im in coco.dataset["images"]],
               "targets": len(ids), "small_targets": int(small.sum()), "metrics": scores,
               "comparisons": changes, "level_definition": "3/4/5 refer to dev FP budgets per image. common = confidence 0.25."}
    if lock:
        payload["threshold_lock_sha256"] = sha(threshold_path)
    atomic_json(out / f"{args.split}_results.json", payload)
    if not lock:
        record = {"contract_sha256": contract_hash, "thresholds": thresholds,
                  "development_results_sha256": sha(out / "development_results.json")}
        if threshold_path.exists() and read(threshold_path) != record:
            raise ValueError("Refusing to replace a different saved threshold lock")
        atomic_json(threshold_path, record)


if __name__ == "__main__":
    main()
