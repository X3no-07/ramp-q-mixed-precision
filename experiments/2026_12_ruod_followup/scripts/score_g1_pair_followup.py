"""Score saved follow-up predictions at the frozen false-positive budgets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from run_g1_pair_development import PREVIOUS, atomic_json, sha
from gate0 import read_ground_truths
from gate0_budget_matching import build_edges, fit_budget_thresholds, matched_indices


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_truths(root, selection):
    truths = []
    for rel in selection:
        path = root / rel
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        truths.append(read_ground_truths(path, root, "val", image))
    return truths


def score_arm(folder, truths, budgets, anchor_score, match_iou, image_mask, target_mask,
              *, thresholds_by_budget=None):
    detections = [[] for _ in truths]
    kept_ids = {int(old_index) + 1: new_index for new_index, old_index in enumerate(np.flatnonzero(image_mask))}
    for det in read_json(folder / "detections.json"):
        image_id = det["image_id"]
        if not 1 <= image_id <= len(image_mask) or not np.isfinite(det["score"]):
            raise ValueError(f"Invalid saved prediction: {folder}")
        if image_id in kept_ids:
            detections[kept_ids[image_id]].append(det)
    edges_by_image = [build_edges(gt, rows, match_iou) for gt, rows in zip(truths, detections)]

    def evaluate(min_score):
        all_hits, counts = [], []
        for gt, rows, edges in zip(truths, detections, edges_by_image):
            hits = matched_indices(edges, min_score)
            all_hits.extend(index in hits for index in range(len(gt)))
            counts.append([len(hits), sum(row["score"] >= min_score for row in rows) - len(hits)])
        return np.asarray(all_hits, dtype=bool), np.asarray(counts)

    anchor_hits, anchor_counts = evaluate(anchor_score)
    with np.load(folder / "targets.npz") as saved:
        if not (np.array_equal(anchor_hits, saved["matched"][target_mask])
                and np.array_equal(anchor_counts, saved["image_counts"][image_mask])):
            raise ValueError(f"Fixed-threshold replay differs from inference: {folder}")

    if thresholds_by_budget is not None:
        result = {}
        for budget in budgets:
            threshold = thresholds_by_budget[budget]
            hits, counts = evaluate(float("inf") if threshold is None else threshold)
            result[budget] = (threshold, hits, int(counts[:, 1].sum()))
        return result

    fitted = fit_budget_thresholds(([det["score"] for det in rows] for rows in detections), edges_by_image, budgets)
    result = {}
    for budget, (threshold, expected_fp) in fitted.items():
        hits, counts = evaluate(float("inf") if threshold is None else threshold)
        observed_fp = int(counts[:, 1].sum())
        if observed_fp != expected_fp:
            raise ValueError(f"Budget replay differs from curve: {folder}")
        result[budget] = (threshold, hits, observed_fp)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exclude-calibration-duplicates", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    run = root / ("smoke" if args.smoke else "full")
    marker = read_json(run / "completed.json")
    expected_draws = 1 if args.smoke else 5
    if marker != {"complete": True, "draws": expected_draws, "smoke": args.smoke}:
        raise ValueError("Unexpected completion marker")
    frozen_path = root / "protocol.json"
    previous_path = PREVIOUS / "protocol.json"
    contract = read_json(run / "contract.json")
    if (contract["followup_protocol_sha256"] != sha(frozen_path)
            or contract["protocol_sha256"] != sha(previous_path)):
        raise ValueError("Run contract hashes do not match")
    frozen, previous = read_json(frozen_path), read_json(previous_path)
    selection = frozen["selection"][:3] if args.smoke else frozen["selection"]
    for relative, digest in frozen["sha256"].items():
        if sha(root / "inputs" / relative) != digest:
            raise ValueError(f"Evaluation input hash differs: {relative}")
    truths = load_truths(root / "inputs", selection)
    target_ids = [gt.target_id for rows in truths for gt in rows]
    if target_ids != read_json(run / "target_ids.json"):
        raise ValueError("Ground-truth identity or ordering differs from inference")
    calibration_hashes = {identity["sha256"] for name, identity in previous["inputs"].items()
                          if name.startswith("images/train/")}
    duplicates = [name for name in selection if frozen["sha256"][name] in calibration_hashes]
    excluded = set(duplicates) if args.exclude_calibration_duplicates else set()
    image_mask = np.asarray([name not in excluded for name in selection], dtype=bool)
    target_mask = np.repeat(image_mask, [len(rows) for rows in truths])
    truths = [rows for rows, keep in zip(truths, image_mask) if keep]
    target_ids = [gt.target_id for rows in truths for gt in rows]
    small = np.array([(gt.box[2] - gt.box[0]) * (gt.box[3] - gt.box[1]) <= 1024
                      for rows in truths for gt in rows], dtype=bool)
    budgets = [len(truths) * value for value in frozen["budgets_fp_per_image"]]
    arms = list(contract["arms"])
    pairs = (("pair_5", "Q"), ("pair_5", "stem"), ("pair_5", "G1"), ("G1", "Q"))
    rows, comparisons, metrics = [], [], []
    for draw in range(expected_draws):
        directory = run / f"draw{draw}"
        if not excluded:
            metrics.append(read_json(directory / "metrics.json"))
        scores = {arm: score_arm(directory / arm, truths, budgets, previous["primary_conf"],
                                 previous["match_iou"], image_mask, target_mask) for arm in arms}
        for budget in budgets:
            for arm in arms:
                threshold, hits, fp = scores[arm][budget]
                rows.append({"draw": draw, "budget": budget, "arm": arm, "threshold": threshold,
                             "fp": fp, "hits": int(hits.sum()), "small_hits": int((hits & small).sum())})
            for candidate, baseline in pairs:
                new_hits, old_hits = scores[candidate][budget][1], scores[baseline][budget][1]
                gained, lost = new_hits & ~old_hits, old_hits & ~new_hits
                comparisons.append({"draw": draw, "budget": budget, "candidate": candidate,
                                    "baseline": baseline, "gained": int(gained.sum()), "lost": int(lost.sum()),
                                    "net": int(gained.sum() - lost.sum()),
                                    "small_net": int((gained & small).sum() - (lost & small).sum()),
                                    "gained_ids": [target_ids[i] for i in np.flatnonzero(gained)],
                                    "lost_ids": [target_ids[i] for i in np.flatnonzero(lost)]})
        print(f"Scored draw {draw + 1}/{expected_draws}", flush=True)
    filename = "fixed_fp_without_calibration_duplicates.json" if args.exclude_calibration_duplicates else "fixed_fp_summary.json"
    atomic_json(run / filename, {"images": len(truths), "targets": len(target_ids),
        "small_targets": int(small.sum()), "match_iou": previous["match_iou"],
        "calibration_duplicate_images": duplicates, "excluded_images": sorted(excluded),
        "method": "Global per-arm threshold, keep the most predictions under the FP cap without splitting score ties. "
                  "Thresholds are determined using evaluation labels for descriptive fixed-FP comparison.",
        "fixed_confidence_metrics": metrics, "budget_metrics": rows, "paired_target_changes": comparisons})


if __name__ == "__main__":
    main()
