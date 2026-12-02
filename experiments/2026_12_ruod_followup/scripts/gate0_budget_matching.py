"""Target matching and score-tie-aware development operating points for Gate0."""

from collections import defaultdict

import numpy as np

from gate0 import box_iou


def build_edges(truths, detections, match_iou):
    # Match gate0.match_targets, including its tie order and class constraint.
    boxes_by_class = defaultdict(list)
    for index, truth in enumerate(truths):
        boxes_by_class[truth.class_id].append((index, truth.box))
    edges = []
    for det_index, det in enumerate(detections):
        x, y, w, h = det["bbox"]
        for target_index, box in boxes_by_class[det["category_id"]]:
            iou = box_iou(box, (x, y, x + w, y + h))
            if iou >= match_iou:
                edges.append((iou, det["score"], target_index, det_index))
    return sorted(edges, reverse=True)


def matched_indices(edges, min_score):
    used_detections, hits = set(), set()
    for _, score, target_index, det_index in edges:
        if score < min_score or target_index in hits or det_index in used_detections:
            continue
        hits.add(target_index)
        used_detections.add(det_index)
    return hits


def fit_budget_thresholds(image_scores, edges_by_image, budgets):
    # Count all predictions with an equal score as one threshold change.
    fp_changes = defaultdict(int)
    for scores, edges in zip(image_scores, edges_by_image, strict=True):
        for score in scores:
            fp_changes[score] += 1
        previous_hits = 0
        for score in sorted({edge[1] for edge in edges}, reverse=True):
            hits = len(matched_indices(edges, score))
            fp_changes[score] -= hits - previous_hits
            previous_hits = hits
    thresholds = sorted(fp_changes, reverse=True)
    cumulative_fp = np.cumsum([fp_changes[score] for score in thresholds])
    if np.any(np.diff(cumulative_fp) < 0):
        raise ValueError("Development FP curve is not monotonic")
    fitted = {}
    for budget in budgets:
        index = int(np.searchsorted(cumulative_fp, budget, side="right")) - 1
        fitted[budget] = (thresholds[index], int(cumulative_fp[index])) if index >= 0 else (None, 0)
    return fitted
