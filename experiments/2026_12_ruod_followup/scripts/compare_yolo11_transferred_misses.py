"""Re-score the historical YOLO11n output using its saved development thresholds."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from run_yolov8_ruod_quant import OUTPUT, STAGE, gate0, read
from run_strong_calibration_development import atomic_json, sha
from gate0_budget_matching import build_edges, matched_indices


def main():
    root = STAGE / "artifacts/g1_pair_followup_20261201"
    run = root / "full"
    source = run / "transferred_thresholds.json"
    saved = read(source)
    selection = read(root / "protocol.json")["selection"]
    excluded = set(saved["excluded_images"])
    truths, ids = {}, []
    for image_id, relative in enumerate(selection, 1):
        if relative in excluded:
            continue
        path = root / "inputs" / relative
        rows = gate0.read_ground_truths(path, root / "inputs", "val", cv2.imread(str(path)))
        truths[image_id] = rows
        ids.extend(gt.target_id for gt in rows)
    assert (len(truths), len(ids)) == (saved["supplemental_images"], saved["target_count"])
    ids = np.asarray(ids)
    summaries = []
    for draw in range(5):
        masks, scores, cuts = {}, {}, {}
        for arm in ("Q", "pair_5", "G1"):
            grouped = defaultdict(list)
            for det in read(run / f"draw{draw}" / arm / "detections.json"):
                if det["image_id"] in truths:
                    grouped[det["image_id"]].append(det)
            edges = {i: build_edges(gt, grouped[i], 0.5) for i, gt in truths.items()}
            best = []
            for i, rows in truths.items():
                values = [float("-inf")] * len(rows)
                for _, score, target, _ in edges[i]:
                    values[target] = max(values[target], score)
                best.extend(values)
            scores[arm] = np.array(best)
            for op in saved["operating_points"]:
                if op["draw"] != draw or op["arm"] != arm:
                    continue
                level, threshold = op["nominal_fp_per_image"], op["threshold"]
                cuts[arm, level] = threshold
                hits = []
                for i, gt in truths.items():
                    matches = matched_indices(edges[i], threshold)
                    hits.extend(j in matches for j in range(len(gt)))
                masks[arm, level] = np.asarray(hits, dtype=bool)
                fp = sum(d["score"] >= threshold for rows in grouped.values() for d in rows) - sum(hits)
                assert (sum(hits), fp) == (op["hits"], op["observed_fp"])
            del grouped
        for level in (3, 4, 5):
            for new, old in (("G1", "Q"), ("pair_5", "G1")):
                a, b = masks[new, level], masks[old, level]
                row = {"draw": draw, "level": level, "candidate": new, "baseline": old}
                for key, subset, missing in (("candidate_only", a & ~b, old), ("baseline_only", b & ~a, new)):
                    values = scores[missing][subset]
                    row[key] = {"n": int(subset.sum()),
                                "score_below_threshold": int((np.isfinite(values) & (values < cuts[missing, level])).sum()),
                                "no_matching_post_nms_candidate": int((~np.isfinite(values)).sum()),
                                "one_to_one_assignment": int((values >= cuts[missing, level]).sum())}
                    if new == "pair_5":
                        prev = next(t for t in saved["two_layer_transitions"] if t["draw"] == draw
                                    and t["nominal_fp_per_image"] == level and t["baseline"] == old)
                        assert ids[subset].tolist() == prev["pair_only" if key == "candidate_only" else "baseline_only"]
                summaries.append(row)
        print(f"Replayed YOLO11n draw {draw + 1}/5", flush=True)
    atomic_json(OUTPUT / "yolo11_same_protocol.json", {"images": len(truths), "targets": len(ids),
                "source_sha256": sha(source), "results": summaries})


if __name__ == "__main__":
    main()
