"""Fit frozen post-NMS scorers on the original development data only."""
import os
from pathlib import Path
import traceback

from prepare_yolov8_single_pass import BASE, RUN, lock_json, log

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import cv2
import numpy as np
import torch
from torch.nn import functional as F
import run_yolov8_ruod_quant as q
from gate0_budget_matching import build_edges, fit_budget_thresholds, matched_indices
from run_strong_calibration_development import sha

EVAL = BASE / "evaluation"
MODELS = ("ordinary", "score_class_control", "unstable")
ARMS = ("raw", *MODELS)


def checked_protocol():
    p = q.read(RUN / "protocol.json")
    plan, manifest, _, _, _ = q.checked_inputs()
    if (sha(q.ROOT / "manifest.json") != p["source_manifest_sha256"]
            or sha(EVAL / "contract.json") != p["source_contract_sha256"]
            or p["arms"] != list(ARMS) or p["budgets"] != [3, 4, 5]
            or plan["confidence"] != .25 or plan["match_iou"] != .5):
        raise ValueError("Source experiment or protocol differs")
    return p, manifest


def image_info(rows, source):
    out = []
    for r in rows:
        path = Path(r["path"])
        if sha(path) != r["sha256"] or sha(q.gate0.label_path_for(path, source, "val")) != r["label_sha256"]:
            raise ValueError(f"Image or label identity changed: {path}")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Unreadable image: {path}")
        gt = q.gate0.read_ground_truths(path, source, "val", bgr)
        out.append((bgr.shape[:2], gt))
    ids = [obj.target_id for _, truths in out for obj in truths]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate target identity")
    return out


def prediction_blocks(folder, count, hashes, root):
    for start in range(0, count, q.BLOCK_SIZE):
        end = min(count, start + q.BLOCK_SIZE)
        path = folder / f"images_{start:04d}_{end:04d}.npz"
        if sha(path) != hashes[str(path.relative_to(root))]:
            raise ValueError(f"Changed prediction cache: {path}")
        with np.load(path, allow_pickle=False) as f:
            offsets, a = f["offsets"], f["xyxy_score_class"]
        if (a.ndim != 2 or a.shape[1] != 6 or len(offsets) != end - start + 1
                or offsets[0] != 0 or offsets[-1] != len(a) or np.any(np.diff(offsets) < 0)
                or np.any(np.diff(offsets) > 1000) or not np.isfinite(a).all()
                or np.any(a[:, 2:4] < a[:, :2]) or np.any(a[:, 4] < .001) or np.any(a[:, 4] > 1)
                or np.any(a[:, 5] != a[:, 5].astype(int)) or np.any((a[:, 5] < 0) | (a[:, 5] >= 10))):
            raise ValueError(f"Invalid post-NMS candidate matrix: {path}")
        for i, (left, right) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            yield start + i, a[left:right]


def raw_edges(truth, a):
    dets = [{"bbox": (x, y, x2-x, y2-y), "score": s, "category_id": int(c)}
            for x, y, x2, y2, s, c in a.tolist()]
    return build_edges(truth, dets, .5)


def changed_scores(edges, scores):
    return sorted(((iou, float(scores[d]), t, d) for iou, _, t, d in edges), reverse=True)


def matches(edges, cut):
    targets, detections = set(), set()
    for iou, score, t, d in edges:
        if score >= cut and t not in targets and d not in detections:
            targets.add(t)
            detections.add(d)
            yield t, d, iou


def features(a, shape):
    h, w = shape
    p = np.clip(a[:, 4], 1e-6, 1-1e-6)
    x1, y1, x2, y2 = a[:, :4].T
    return np.column_stack((np.log(p) - np.log1p(-p),
                            np.log(np.maximum((x2-x1)/w, 1e-6)), np.log(np.maximum((y2-y1)/h, 1e-6)),
                            (x1+x2)/(2*w), (y1+y2)/(2*h), np.eye(10)[a[:, 5].astype(int)]))


def score_boxes(a, shape, model):
    """Requires just a single post-NMS box list, original image size and fitted coefficients."""
    x = features(a, shape)
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = x[:, 0] + z @ np.asarray(model["weight"]) + model["bias"]
    return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))


def training_data(p, dev, historic):
    chosen = p["fit_indices"]
    loc = {idx: i for i, idx in enumerate(chosen)}
    truth_offsets = np.cumsum([0] + [len(dev[idx][1]) for idx in chosen])
    n_gt = int(truth_offsets[-1])
    present = np.zeros(n_gt, dtype=np.int8)
    fit_x, fit_y, image_ids, target_ids = [], [], [], []
    for draw in range(5):
        for idx, a in prediction_blocks(EVAL / f"draw{draw}/development/Q", len(dev), p["development_Q_sha256"], EVAL):
            if idx not in loc:
                continue
            i = loc[idx]
            shape, truth = dev[idx]
            edges = raw_edges(truth, a)
            hits = matched_indices(edges, .25)
            actual = [len(hits), int((a[:, 4] >= .25).sum()) - len(hits)]
            if actual != historic[draw][idx]:
                raise ValueError(f"Reference match replay differs for calibration {draw+1}, image {idx}")
            for t in hits:
                present[truth_offsets[i] + t] += 1
            y = np.zeros(len(a))
            gt = np.full(len(a), -1, dtype=np.int32)
            for t, d, iou in matches(edges, .001):
                y[d] = iou
                gt[d] = truth_offsets[i] + t
            fit_x.append(features(a, shape))
            fit_y.append(y)
            image_ids.append(np.full(len(a), i, dtype=np.int32))
            target_ids.append(gt)
        log(f"FIT_DATA  calibration {draw+1}/5; replayed 250 training images")
    hist = np.bincount(present, minlength=6)
    return (np.concatenate(fit_x), np.concatenate(fit_y), np.concatenate(image_ids),
            np.concatenate(target_ids), (present > 0) & (present < 5), hist)


def fit_models(p, data):
    x, y, image_idx, gt_idx, unstable, hist = data
    names = p["features"]
    if len(names) != x.shape[1]:
        raise ValueError("Feature definition differs from protocol")
    counts = np.bincount(image_idx, minlength=len(p["fit_indices"]))
    if np.any(counts == 0):
        raise ValueError("An entire fitting image has no candidates")
    base = 1. / (counts[image_idx] * len(counts))
    pos = gt_idx >= 0
    difficult = np.zeros(len(x), dtype=bool)
    difficult[pos] = unstable[gt_idx[pos]]
    if not difficult.any() or not (pos & ~difficult).any():
        raise ValueError("No variation in training labels")
    weighted = base.copy()
    weighted[difficult] *= 3.
    weighted[pos] *= base[pos].sum() / weighted[pos].sum()
    # Same positive mass per class/score bin, with no individual instability label for the control.
    breaks = np.array([.05, .1, .2, .25, .4, .6, .8])
    groups = np.argmax(x[pos, 5:], axis=1) * 8 + np.searchsorted(np.log(breaks/(1-breaks)), x[pos, 0], side="right")
    with_added = np.bincount(groups, weighted[pos], minlength=80)
    original = np.bincount(groups, base[pos], minlength=80)
    control = base.copy()
    control[pos] *= (with_added[groups] / original[groups])
    if (not np.allclose(np.bincount(groups, control[pos], minlength=80), with_added)
            or not np.allclose([base.sum(), control.sum(), weighted.sum()], 1)):
        raise ValueError("Positive/negative weight normalization failed")
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    z = torch.from_numpy(np.ascontiguousarray((x-mean) / scale))
    offset = torch.from_numpy(x[:, 0].copy())
    target = torch.from_numpy(y)
    models = {}
    for name, weights in zip(MODELS, (base, control, weighted), strict=True):
        w = torch.zeros(len(names), dtype=torch.float64, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, requires_grad=True)
        factor = torch.from_numpy(weights)
        optim = torch.optim.Adam([w, b], lr=.03)
        for step in range(1, 101):
            optim.zero_grad(set_to_none=True)
            pred = offset + z @ w + b
            loss = (factor * F.binary_cross_entropy_with_logits(pred, target, reduction="none")).sum()
            loss = loss + .0005 * (w.square().sum() + b.square())
            loss.backward()
            if not (torch.isfinite(loss) and torch.isfinite(w.grad).all() and torch.isfinite(b.grad)):
                raise ValueError(f"Non-finite fit for {name}")
            optim.step()
            if step % 25 == 0:
                log(f"FIT  {name} step {step}/100")
        models[name] = {"weight": w.detach().numpy().tolist(), "bias": b.item(), "mean": mean.tolist(),
                        "scale": scale.tolist(), "features": names, "final_loss": loss.item()}
    stats = {"images": len(counts), "targets": len(unstable), "unstable_targets": int(unstable.sum()),
             "target_hit_frequency_0_to_5": hist.tolist(), "candidate_rows": len(y), "positive_rows": int(pos.sum()),
             "positive_rows_with_unstable_target": int(difficult.sum())}
    return models, stats


def dev_thresholds(p, dev, models, historic):
    selected = set(p["threshold_indices"])
    locks = []
    for draw in range(5):
        values, edges = {a: [] for a in ARMS}, {a: [] for a in ARMS}
        for i, a in prediction_blocks(EVAL / f"draw{draw}/development/Q", len(dev), p["development_Q_sha256"], EVAL):
            if i not in selected:
                continue
            shape, truth = dev[i]
            original = raw_edges(truth, a)
            n = len(matched_indices(original, .25))
            if [n, int((a[:, 4] >= .25).sum())-n] != historic[draw][i]:
                raise ValueError("Raw reference check failed on threshold data")
            for arm in ARMS:
                s = a[:, 4] if arm == "raw" else score_boxes(a, shape, models[arm])
                values[arm].append(s)
                edges[arm].append(original if arm == "raw" else changed_scores(original, s))
        thresholds = {}
        for arm in ARMS:
            cut = fit_budget_thresholds(values[arm], edges[arm], [b*len(selected) for b in p["budgets"]])
            thresholds[arm] = {str(b): list(cut[b*len(selected)]) for b in p["budgets"]}
        locks.append(thresholds)
        log(f"THRESHOLDS  calibration {draw+1}/5; fitted cutoffs on 100 separate images")
    return locks


def main():
    log("FIT_START  using cached development predictions, checking file identities")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    p, manifest = checked_protocol()
    if (set(p["fit_indices"]) & set(p["threshold_indices"])
            or sorted(p["fit_indices"] + p["threshold_indices"]) != list(range(350))):
        raise ValueError("Fit and threshold partitions overlap or are incomplete")
    results = q.read(EVAL / "development_results.json")
    if results["images"] != [Path(r["path"]).name for r in manifest["development"]]:
        raise ValueError("Original cache image order differs")
    historic = {r["draw"]: r["per_image_tp_fp"] for r in results["metrics"] if r["arm"]=="Q" and r["level"]=="common"}
    del results
    dev = image_info(manifest["development"], Path(p["source"]))
    data = training_data(p, dev, historic)
    models, stats = fit_models(p, data)
    del data
    log(f"FIT_DONE  unstable targets {stats['unstable_targets']}/{stats['targets']}; fitting thresholds")
    thresholds = dev_thresholds(p, dev, models, historic)
    lock_json(RUN / "scorer_lock.json", {"protocol_sha256": sha(RUN / "protocol.json"),
              "fitter_sha256": sha(Path(__file__)), "models": models, "thresholds": thresholds, "training": stats})
    log("SCORERS_READY  weights and operational thresholds frozen; ready for fresh-image evaluation")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED_FIT  {exc!r}")
        (RUN / "fit_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
