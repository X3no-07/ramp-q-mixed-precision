"""Fast matched-target mask for the Gate0 greedy matcher.

The caller only needs the matched mask. Scores and boxes remain untouched for
COCO AP and for saving detections. Candidate order matches reverse tuple sorting
in gate0.match_targets, including confidence and both index tie-breakers.
"""
import numpy as np


def matched_mask(ground_truths, detections, primary_conf, match_iou):
    matched = np.zeros(len(ground_truths), dtype=bool)
    if not ground_truths or not detections:
        return matched
    gt_box = np.asarray([item.box for item in ground_truths], dtype=np.float64)
    gt_class = np.asarray([item.class_id for item in ground_truths])
    det_box = np.asarray([item.box for item in detections], dtype=np.float64)
    det_class = np.asarray([item.class_id for item in detections])
    det_conf = np.asarray([item.confidence for item in detections], dtype=np.float64)
    overlap = np.maximum(0.0, np.minimum(gt_box[:, None, 2:], det_box[None, :, 2:])
                         - np.maximum(gt_box[:, None, :2], det_box[None, :, :2]))
    intersection = overlap[:, :, 0] * overlap[:, :, 1]
    gt_sizes = np.maximum(0.0, gt_box[:, 2:] - gt_box[:, :2])
    det_sizes = np.maximum(0.0, det_box[:, 2:] - det_box[:, :2])
    gt_area = gt_sizes[:, 0] * gt_sizes[:, 1]
    det_area = det_sizes[:, 0] * det_sizes[:, 1]
    union = gt_area[:, None] + det_area[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    eligible = ((gt_class[:, None] == det_class[None, :])
                & (det_conf[None, :] >= primary_conf) & (iou >= match_iou))
    gt_indices, det_indices = np.nonzero(eligible)
    order = np.lexsort((det_indices, gt_indices, det_conf[det_indices],
                        iou[gt_indices, det_indices]))[::-1]
    used = np.zeros(len(detections), dtype=bool)
    for index in order:
        gt, det = gt_indices[index], det_indices[index]
        if not matched[gt] and not used[det]:
            matched[gt] = True
            used[det] = True
    return matched
