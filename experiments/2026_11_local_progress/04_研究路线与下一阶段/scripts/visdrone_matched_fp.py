"""Offline VisDrone test-dev comparison using the frozen Report 95 prediction archive."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import zipfile

import numpy as np


STAGE = Path(__file__).resolve().parents[1]
INPUT = STAGE / "artifacts" / "20261107_measurement_controls"
BUNDLE = INPUT / "cloud_bundle"
DELIVERY = INPUT / "cloud_attempt_02" / "final"
OUTPUT = STAGE / "artifacts" / "visdrone_matched_fp"
sys.path.insert(0, str(BUNDLE / "lib"))
import gate1_ignore_aware_evaluation as reference


ARMS = (
    "fp32", "q_mse", "r_mse", "q_abs0", "r_abs0", "q_abs1", "r_abs1",
    "q_abs2", "r_abs2", "r_G2", "r_G3", "r_G8",
)
TRANSFER_ARMS = ("q_mse", "r_mse")
OLD_COUNTS = ((1479, 936, 467, 469), (1687, 996, 479, 517), (1484, 984, 430, 554))
CONFIDENCE = 0.25
NMS_FLOOR = 0.001
BOUNDARY_BAND = 0.10
MIN_GROUP_COUNT = 50
RESAMPLES = 2000
SEED = 20261123
GROUP_COUNT = 30


@dataclass(slots=True)
class Detections:
    scores: np.ndarray
    groups: np.ndarray
    # Score-0 GT may absorb an unmatched detection. It can still match a positive.
    possible_fp: np.ndarray
    edge_targets: np.ndarray
    edge_detections: np.ndarray
    target_count: int

    def match(self, selected):
        target_hits = bytearray(self.target_count)
        claimed = bytearray(len(self.scores))
        allowed_edges = selected[self.edge_detections]
        targets = self.edge_targets[allowed_edges].tolist()
        detections = self.edge_detections[allowed_edges].tolist()
        for target, detection in zip(targets, detections):
            if not target_hits[target] and not claimed[detection]:
                target_hits[target] = claimed[detection] = 1
        fp = np.count_nonzero(selected & self.possible_fp & ~np.frombuffer(claimed, bool))
        return np.frombuffer(target_hits, bool), int(fp)


@dataclass(slots=True)
class Evaluation:
    hits: list[np.ndarray]
    fp: np.ndarray
    counts: np.ndarray


def level(anchors):
    return np.searchsorted((6400, 8000), anchors, side="right")


def logit(scores):
    # Scores at exactly 0 or 1 are finite after clipping for the offset fit.
    scores = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(scores) - np.log1p(-scores)


def overlap_matrix(detections, targets, *, absorb=False):
    intersection_size = np.maximum(
        0, np.minimum(detections[:, None, 2:], targets[None, :, 2:])
        - np.maximum(detections[:, None, :2], targets[None, :, :2]),
    )
    intersection = intersection_size[:, :, 0] * intersection_size[:, :, 1]
    detection_size = detections[:, 2:] - detections[:, :2]
    area = (detection_size[:, 0] * detection_size[:, 1])[:, None]
    if not absorb:
        target_size = targets[:, 2:] - targets[:, :2]
        area = area + target_size[:, 0] * target_size[:, 1] - intersection
    return intersection / area


def prepare_targets(ground_truth, width, height, integral):
    positives, ignored = [], []
    for target in ground_truth:
        category = target["category"]
        if category not in reference.EVALUATED_CATEGORIES:
            continue
        if reference.raster_ignore_fraction(target["bbox_xywh"], integral, width, height) >= 0.5:
            continue
        x1, y1, x2, y2 = reference._xyxy(target["bbox_xywh"], width, height)
        if x2 > x1 and y2 > y1:
            collection = positives if target["score"] == 1 else ignored
            collection.append((target, (x1, y1, x2, y2)))
    return positives, ignored


def prepare_detections(values, anchors, scores, positives, ignored, width, height, integral):
    categories = values[:, 5].astype(np.int32)
    if (not np.array_equal(categories, values[:, 5]) or np.any((categories < 1) | (categories > 10))
            or np.any((anchors < 0) | (anchors >= 8400))):
        raise ValueError("Invalid archived category or anchor")
    xywh = values[:, :4]
    xyxy = np.concatenate((xywh[:, :2], xywh[:, :2] + xywh[:, 2:]), axis=1)
    np.clip(xyxy, 0, (width, height, width, height), out=xyxy)
    eligible = np.all(xyxy[:, 2:] > xyxy[:, :2], axis=1)
    if integral is not None:
        eligible &= np.fromiter(
            (reference.raster_ignore_fraction(box, integral, width, height) < 0.5
             for box in xywh.tolist()), dtype=bool, count=len(values),
        )
    possible_fp = eligible.copy()
    pos_categories = np.array([target["category"] for target, _ in positives], dtype=np.int32)
    ignore_categories = np.array([target["category"] for target, _ in ignored], dtype=np.int32)
    pos_boxes = np.array([box for _, box in positives]).reshape(-1, 4)
    ignore_boxes = np.array([box for _, box in ignored]).reshape(-1, 4)
    physical_lines = np.array([target["physical_line_zero_based"] for target, _ in positives])
    pair_targets, pair_detections, pair_ious = [], [], []
    for category in np.unique(categories[eligible]):
        candidate = np.flatnonzero(eligible & (categories == category))
        target = np.flatnonzero(pos_categories == category)
        if target.size:
            ious = overlap_matrix(xyxy[candidate], pos_boxes[target])
            detection_index, target_index = np.where(ious >= 0.5)
            pair_detections.append(candidate[detection_index])
            pair_targets.append(target[target_index])
            pair_ious.append(ious[detection_index, target_index])
        absorbed_by = np.flatnonzero(ignore_categories == category)
        if absorbed_by.size:
            overlaps = overlap_matrix(xyxy[candidate], ignore_boxes[absorbed_by], absorb=True)
            possible_fp[candidate[np.any(overlaps >= 0.5, axis=1)]] = False

    targets = np.concatenate(pair_targets) if pair_targets else np.empty(0, dtype=np.intp)
    detections = np.concatenate(pair_detections) if pair_detections else np.empty(0, dtype=np.intp)
    ious = np.concatenate(pair_ious) if pair_ious else np.empty(0)
    # The frozen project matcher ranks by IoU first, then original score and IDs.
    order = np.lexsort((detections, physical_lines[targets], scores[detections], ious))[::-1]
    groups = ((categories - 1) * 3 + level(anchors)).astype(np.uint8)
    return Detections(scores, groups, possible_fp, targets[order], detections[order], len(positives))


def split_prefixes(members):
    prefixes = [Path(member["image_id"]).name.split("_")[0] for member in members]
    counts = Counter(prefixes)
    assignments, sizes = {}, [0, 0]
    for prefix in sorted(counts, key=lambda key: (-counts[key], key)):
        fold = 0 if sizes[0] <= sizes[1] else 1
        assignments[prefix] = fold
        sizes[fold] += counts[prefix]
    return prefixes, np.array([assignments[prefix] for prefix in prefixes]), assignments


def accumulate_transfer(raw, lookup, fold, accumulators):
    float_scores = raw[lookup["fp32"], 4:]
    classes, anchors = np.nonzero(np.abs(float_scores - CONFIDENCE) < BOUNDARY_BAND)
    scores = float_scores[classes, anchors]
    groups = classes * 3 + level(anchors)
    weights = 1 - np.abs(scores.astype(np.float64) - CONFIDENCE) / BOUNDARY_BAND
    float_logits = logit(scores)
    for arm in accumulators:
        differences = float_logits - logit(raw[lookup[arm], classes + 4, anchors])
        accumulators[arm][fold] += (
            np.bincount(groups, minlength=GROUP_COUNT),
            np.bincount(groups, weights=weights, minlength=GROUP_COUNT),
            np.bincount(groups, weights=weights * differences, minlength=GROUP_COUNT),
        )


def load_cohort():
    task_path = BUNDLE / "task.json"
    task = json.loads(task_path.read_bytes())
    members = task["members"]
    names = list(task["arms"])
    lookup = {name: index for index, name in enumerate(names)}
    prefixes, folds, assignments = split_prefixes(members)
    arms = {name: [] for name in ARMS}
    fixed_hits = {name: [] for name in ARMS}
    fixed_fp = {name: [] for name in ARMS}
    fixed_count = {name: [] for name in ARMS}
    accumulators = {arm: np.zeros((2, 3, GROUP_COUNT)) for arm in TRANSFER_ARMS}
    receipt = json.loads((DELIVERY / "LOCAL_DELIVERY_VERIFICATION.json").read_bytes())
    summary = (DELIVERY / "cloud_summary.zip").read_bytes()
    if sha256(summary).hexdigest() != receipt["archives"]["cloud_summary.zip"]["sha256"]:
        raise ValueError("The local summary ZIP does not match its verification receipt")
    with zipfile.ZipFile(io.BytesIO(summary)) as summary_zip:
        manifest = json.loads(summary_zip.read("results/manifest.json"))
    archive_path = DELIVERY / "cloud_raw_results.tar"
    if archive_path.stat().st_size != receipt["archives"]["cloud_raw_results.tar"]["bytes"]:
        raise ValueError("The prediction archive size does not match its verification receipt")
    if len(members) != 1610 or len(manifest) != len(members) or len(names) != 19:
        raise ValueError("Unexpected Report 95 cohort or model configuration count")

    print(f"开始复核 {len(members)} 张图、{len(arms)} 个配置。")
    with (
        tarfile.open(archive_path, "r:") as archive,
        zipfile.ZipFile(BUNDLE / "assets" / "testdev.zip") as labels,
    ):
        archive_members = {entry.name: entry for entry in archive.getmembers() if entry.isfile()}
        if set(archive_members) != {f"results/{row['path']}" for row in manifest}:
            raise ValueError("The TAR member list does not match the image manifest")
        for index, (member, record, fold) in enumerate(zip(members, manifest, folds, strict=True)):
            image_id = member["image_id"]
            if record["image_id"] != image_id:
                raise ValueError(f"Image manifest order changed at {image_id}")
            annotation = labels.read(member["annotation"])
            if sha256(annotation).hexdigest() != member["annotation_sha256"]:
                raise ValueError(f"Annotation SHA-256 mismatch: {image_id}")
            width, height = member["width"], member["height"]
            ground_truth = reference.parse_ground_truth(annotation.decode("utf-8-sig"), image_id)
            integral = reference._ignore_integral(ground_truth, width, height)
            positives, ignored = prepare_targets(ground_truth, width, height, integral)
            with archive.extractfile(archive_members[f"results/{record['path']}"]) as entry:
                payload = entry.read()
            if len(payload) != record["bytes"] or sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError(f"Prediction SHA-256 mismatch: {image_id}")

            with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
                raw = saved["raw"]
                boxes, anchors, offsets = saved["boxes"], saved["anchors"], saved["offsets"]
                hits, fp = saved["hits"], saved["fp"]
                target_ids = [target["target_id"] for target, _ in positives]
                if (raw.shape != (19, 14, 8400) or raw.dtype != np.float32
                        or hits.shape != (len(names), len(positives))
                        or saved["target_ids"].tolist() != target_ids):
                    raise ValueError(f"Unexpected archive arrays or target IDs: {image_id}")
                accumulate_transfer(raw, lookup, fold, accumulators)
                for arm, entries in arms.items():
                    slot = lookup[arm]
                    region = slice(offsets[slot], offsets[slot + 1])
                    values = boxes[region]
                    indexes = anchors[region]
                    categories = values[:, 5].astype(np.int32)
                    scores = raw[slot, categories + 3, indexes]
                    if (not np.array_equal(scores, values[:, 4])
                            or not np.all((scores > NMS_FLOOR) & (scores <= 1))):
                        raise ValueError(f"Archived and raw scores differ: {image_id} {arm}")
                    prepared = prepare_detections(
                        values, indexes, scores, positives, ignored, width, height, integral,
                    )
                    selected = scores >= CONFIDENCE
                    actual_hits, actual_fp = prepared.match(selected)
                    if not np.array_equal(actual_hits, hits[slot]) or actual_fp != int(fp[slot]):
                        raise ValueError(f"Fixed 0.25 replay failed: {image_id} {arm}")
                    entries.append(prepared)
                    fixed_hits[arm].append(actual_hits)
                    fixed_fp[arm].append(actual_fp)
                    fixed_count[arm].append(np.count_nonzero(selected))
            if (index + 1) % 100 == 0 or index + 1 == len(members):
                print(f"  已复核 {index + 1}/{len(members)} 张")
    fixed = {
        arm: Evaluation(fixed_hits[arm], np.array(fixed_fp[arm]), np.array(fixed_count[arm]))
        for arm in ARMS
    }
    return arms, fixed, accumulators, prefixes, folds, assignments


def score_cutoff(scores, target_count):
    if not scores.size:
        return 1.0
    if target_count <= 0:
        # Keep a float64 threshold distinct from the maximum float32 input.
        return float(np.nextafter(np.float64(scores.max()), np.inf))
    if target_count >= scores.size:
        return NMS_FLOOR
    index = len(scores) - target_count
    boundary = float(np.partition(scores, index)[index])
    return boundary


def fit_count_thresholds(float_entries, entries, folds, groups):
    thresholds = []
    for evaluation_fold in range(2):
        fit = np.flatnonzero(folds != evaluation_fold)
        float_scores = np.concatenate([float_entries[i].scores for i in fit])
        scores = np.concatenate([entries[i].scores for i in fit])
        global_cutoff = score_cutoff(scores, np.count_nonzero(float_scores >= CONFIDENCE))
        if not groups:
            thresholds.append(np.full(GROUP_COUNT, global_cutoff))
            continue
        float_groups = np.concatenate([float_entries[i].groups for i in fit])
        candidate_groups = np.concatenate([entries[i].groups for i in fit])
        counts = np.bincount(float_groups[float_scores >= CONFIDENCE], minlength=GROUP_COUNT)
        cutoffs = np.full(GROUP_COUNT, global_cutoff)
        for group in range(GROUP_COUNT):
            if counts[group] >= MIN_GROUP_COUNT:
                cutoffs[group] = score_cutoff(scores[candidate_groups == group], counts[group])
            else:
                scale = group % 3
                count = int(counts[scale::3].sum())
                if count >= MIN_GROUP_COUNT:
                    cutoffs[group] = score_cutoff(scores[candidate_groups % 3 == scale], count)
        thresholds.append(cutoffs)
    return np.array(thresholds)


def apply_offsets(entries, accumulators, folds):
    shifts = np.empty((2, GROUP_COUNT))
    for evaluation_fold in range(2):
        count, weight, weighted_difference = accumulators[1 - evaluation_fold]
        for group in range(GROUP_COUNT):
            scale = group % 3
            if count[group] >= MIN_GROUP_COUNT:
                selected = slice(group, group + 1)
            elif count[scale::3].sum() >= MIN_GROUP_COUNT:
                selected = slice(scale, None, 3)
            else:
                selected = slice(None)
            total_weight = float(weight[selected].sum())
            shifts[evaluation_fold, group] = (
                weighted_difference[selected].sum() / total_weight if total_weight else 0.0
            )
    scores = [logit(entry.scores) + shifts[fold, entry.groups] for entry, fold in zip(entries, folds)]
    return scores, shifts


def evaluate(entries, scores, cutoffs, *, tie_prefix=None):
    hits, fp, counts = [], [], []
    for entry, values, cutoff in zip(entries, scores, cutoffs, strict=True):
        # Keep the cutoff in float64 so a value just above a float32 score stays distinct.
        cutoff = np.asarray(cutoff, dtype=np.float64)
        if tie_prefix is None:
            selected = values >= cutoff
        else:
            selected = values > cutoff
            tied = np.flatnonzero(values == cutoff)[:tie_prefix]
            selected[tied] = True
            tie_prefix -= len(tied)
        detected, false_positives = entry.match(selected)
        hits.append(detected)
        fp.append(false_positives)
        counts.append(np.count_nonzero(selected))
    return Evaluation(hits, np.array(fp), np.array(counts))


def find_tie_prefix(entries, scores, cutoff, fp_below_budget, budget):
    # Add only the score ties, in saved image and detection order, without
    # changing the matcher or ranking detectors by which boxes are correct.
    total_fp, tie_prefix = fp_below_budget, 0
    cutoff = np.asarray(cutoff, dtype=np.float64)
    for entry, values in zip(entries, scores, strict=True):
        tied = np.flatnonzero(values == cutoff)
        if not tied.size:
            continue
        selected = values > cutoff
        _, previous = entry.match(selected)
        for index in tied:
            selected[index] = True
            _, actual = entry.match(selected)
            total_fp += actual - previous
            previous = actual
            tie_prefix += 1
            if total_fp == budget:
                return tie_prefix
    return None


def match_false_positives(entries, scores, budget):
    unique_scores = np.unique(np.concatenate(scores).astype(np.float64))
    if not unique_scores.size:
        return {"cutoff": 1.0, "tie_prefix": None}, evaluate(entries, scores, [1.0] * len(entries))
    cutoffs = np.r_[np.nextafter(unique_scores[-1], np.inf), unique_scores[::-1]]
    visited = {}

    def probe(index):
        if index not in visited:
            trial = evaluate(entries, scores, [cutoffs[index]] * len(entries))
            visited[index] = int(trial.fp.sum())
        return visited[index]

    # Search observed scores so ties enter together. Score-0 exclusions can create
    # local reversals, so the returned operating point is always measured explicitly.
    left, right, exact = 0, len(cutoffs) - 1, None
    while left <= right:
        index = (left + right) // 2
        actual = probe(index)
        if actual == budget:
            exact = index
            break
        if actual < budget:
            left = index + 1
        else:
            right = index - 1
    tie_prefix = None
    if exact is None and 0 <= left - 1 and left < len(cutoffs):
        fp_above_cutoff = probe(left - 1)
        if fp_above_cutoff < budget < probe(left):
            tie_prefix = find_tie_prefix(entries, scores, cutoffs[left], fp_above_cutoff, budget)
            if tie_prefix is not None:
                exact = left
    if exact is None:
        for index in range(max(0, right - 4), min(len(cutoffs), left + 5)):
            probe(index)
        exact = min(visited, key=lambda index: (
            abs(visited[index] - budget), visited[index] > budget, index,
        ))
    value = float(cutoffs[exact])
    point = evaluate(entries, scores, [value] * len(entries), tie_prefix=tie_prefix)
    if tie_prefix is not None and int(point.fp.sum()) != budget:
        raise ValueError("Replaying a partial score tie did not preserve the FP budget")
    return {"cutoff": value, "tie_prefix": tie_prefix}, point


def bootstrap_interval(net, misses, units=None):
    if units is not None:
        net = np.bincount(units, weights=net)
        misses = np.bincount(units, weights=misses)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(net), size=(RESAMPLES, len(net)), dtype=np.int32)
    denominator = misses[draws].sum(axis=1)
    numerator = net[draws].sum(axis=1)
    valid = denominator > 0
    if not valid.any():
        return [None, None]
    return np.quantile(numerator[valid] / denominator[valid], [0.025, 0.975]).tolist()


def compare(reference_point, baseline, candidate, prefix_units, with_intervals=True):
    misses, recovered, collateral = [], [], []
    for float_hits, base_hits, new_hits in zip(
        reference_point.hits, baseline.hits, candidate.hits, strict=True,
    ):
        missed = float_hits & ~base_hits
        misses.append(np.count_nonzero(missed))
        recovered.append(np.count_nonzero(missed & new_hits))
        collateral.append(np.count_nonzero(float_hits & base_hits & ~new_hits))
    net_by_image = np.array(recovered) - np.array(collateral)
    missed, found, lost, net = map(int, (sum(misses), sum(recovered), sum(collateral), net_by_image.sum()))
    result = {
        "fp32_hits_missed_by_baseline": missed,
        "recovered": found,
        "collateral": lost,
        "net": net,
        "gross_recovery_fraction": found / missed if missed else None,
        "net_recovery_fraction": net / missed if missed else None,
        "baseline_fp": int(baseline.fp.sum()),
        "candidate_fp": int(candidate.fp.sum()),
    }
    if with_intervals:
        result["image_bootstrap_ci95"] = bootstrap_interval(net_by_image, np.array(misses))
        result["prefix_bootstrap_ci95"] = bootstrap_interval(net_by_image, np.array(misses), prefix_units)
    return result


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    arms, fixed, accumulators, prefixes, folds, assignments = load_cohort()
    reference_point = fixed["fp32"]
    prefix_units = np.unique(prefixes, return_inverse=True)[1]
    budget = int(reference_point.fp.sum())
    total_targets = sum(len(hits) for hits in reference_point.hits)
    old_results = []
    for draw, expected in enumerate(OLD_COUNTS):
        old = compare(reference_point, fixed[f"q_abs{draw}"], fixed[f"r_abs{draw}"], prefix_units, False)
        keys = ("fp32_hits_missed_by_baseline", "recovered", "collateral", "net")
        if tuple(old[key] for key in keys) != expected:
            raise ValueError(f"Report 95 count mismatch for calibration draw {draw}: {old}")
        old_results.append({"draw": draw, **old})
    if total_targets != 74707:
        raise ValueError(f"Expected 74,707 eligible targets, got {total_targets}")
    print(f"报告 95 复现通过。三次净找回为 469、517、554。FP32 误检基准为 {budget:,}。")

    evaluations = {(name, "fixed_0.25"): result for name, result in fixed.items()}
    parameters = {}
    for arm in ARMS:
        entries = arms[arm]
        raw_scores = [entry.scores for entry in entries]
        if arm == "fp32":
            evaluations[arm, "equal_fp"] = fixed[arm]
            parameters[f"{arm}/equal_fp"] = {"cutoff": CONFIDENCE, "tie_prefix": None}
            continue
        cutoff, point = match_false_positives(entries, raw_scores, budget)
        evaluations[arm, "equal_fp"] = point
        parameters[f"{arm}/equal_fp"] = cutoff
        print(f"  {arm:<8} 等误检结果：{int(point.fp.sum()):,}（目标 {budget:,}）")
        methods = [("crossfit_equal_detection_count", False)]
        if arm in TRANSFER_ARMS:
            methods.append(("crossfit_class_level_count", True))
        for method, separate_groups in methods:
            thresholds = fit_count_thresholds(arms["fp32"], entries, folds, separate_groups)
            cutoffs = [thresholds[fold, entry.groups] for entry, fold in zip(entries, folds)]
            evaluations[arm, method] = evaluate(entries, raw_scores, cutoffs)
            parameters[f"{arm}/{method}"] = thresholds.tolist()
        if arm in TRANSFER_ARMS:
            scores, shifts = apply_offsets(entries, accumulators[arm], folds)
            method = "crossfit_anchor_transfer"
            evaluations[arm, method] = evaluate(entries, scores, [logit(CONFIDENCE)] * len(entries))
            parameters[f"{arm}/{method}"] = shifts.tolist()
            cutoff, point = match_false_positives(entries, scores, budget)
            evaluations[arm, "anchor_transfer_equal_fp"] = point
            parameters[f"{arm}/anchor_transfer_equal_fp"] = cutoff

    rows = [
        {"arm": arm, "operating_point": operating_point, "detections": int(point.counts.sum()),
         "hits": int(sum(np.count_nonzero(hits) for hits in point.hits)),
         "fp": int(point.fp.sum()), "fp_minus_fp32": int(point.fp.sum()) - budget}
        for (arm, operating_point), point in evaluations.items()
    ]
    comparisons = {}

    def add_comparison(name, baseline, candidate):
        comparisons[name] = {
            "baseline": "/".join(baseline),
            "candidate": "/".join(candidate),
            **compare(reference_point, evaluations[baseline], evaluations[candidate], prefix_units),
        }

    mse = ("q_mse", "equal_fp")
    restored = ("r_mse", "equal_fp")
    add_comparison("primary_mse_g1_equal_fp", mse, restored)
    add_comparison("mse_g1_fixed", ("q_mse", "fixed_0.25"), ("r_mse", "fixed_0.25"))
    add_comparison("mse_transfer_equal_fp", mse, ("q_mse", "anchor_transfer_equal_fp"))
    add_comparison("mse_transfer_vs_g1_equal_fp", restored, ("q_mse", "anchor_transfer_equal_fp"))
    add_comparison(
        "mse_g1_after_both_transfers", ("q_mse", "anchor_transfer_equal_fp"),
        ("r_mse", "anchor_transfer_equal_fp"),
    )
    for name in ("crossfit_equal_detection_count", "crossfit_class_level_count", "crossfit_anchor_transfer"):
        add_comparison(f"mse_{name}", mse, ("q_mse", name))
    for draw in range(3):
        add_comparison(f"absmax_{draw}_g1_equal_fp", (f"q_abs{draw}", "equal_fp"), (f"r_abs{draw}", "equal_fp"))
    for arm in ("r_G2", "r_G3", "r_G8"):
        add_comparison(f"absmax_0_{arm}_equal_fp", ("q_abs0", "equal_fp"), (arm, "equal_fp"))

    primary = comparisons["primary_mse_g1_equal_fp"]
    transfer = comparisons["mse_transfer_equal_fp"]
    practical = comparisons["mse_crossfit_anchor_transfer"]
    g1_rate, transfer_rate = primary["net_recovery_fraction"], transfer["net_recovery_fraction"]
    exact_primary = primary["baseline_fp"] == primary["candidate_fp"] == budget
    exact_transfer = transfer["baseline_fp"] == transfer["candidate_fp"] == budget
    decision = "复核更强校准和更多抽样后再定论文方向"
    if (exact_primary and g1_rate is not None and g1_rate >= 0.30
            and primary["image_bootstrap_ci95"][0] > 0):
        decision = "达到继续验证模块恢复的门槛"
    elif (exact_primary and exact_transfer and g1_rate is not None and g1_rate < 0.10
          and transfer_rate is not None and transfer_rate >= 0.40
          and practical["net_recovery_fraction"] is not None
          and practical["net_recovery_fraction"] >= 0.40
          and abs(practical["candidate_fp"] - budget) <= 0.05 * budget):
        decision = "优先验证漏检原因和分数校正"

    report = {
        "status": "completed",
        "scope": "Exploratory reanalysis of archived simulated outputs. No model forwards or official AP.",
        "cohort": "VisDrone2019-DET test-dev",
        "images": len(prefixes),
        "eligible_targets": total_targets,
        "fp32_fixed_false_positives": budget,
        "historical_replay": old_results,
        "fold_sizes": np.bincount(folds).tolist(),
        "prefix_to_fold": assignments,
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": SEED,
        "threshold_transfer": "Weighted paired-anchor logit shifts fit on the opposite prefix fold.",
        "confidence_band": [CONFIDENCE - BOUNDARY_BAND, CONFIDENCE + BOUNDARY_BAND],
        "nms_candidate_floor": NMS_FLOOR,
        "matching_iou": 0.5,
        "equal_fp_tie_order": "Archived image order, then saved detection order within each image.",
        "oracle_note": "Equal-FP operating points use test-dev labels. Label-free transfers are reported separately.",
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "operating_points": rows,
        "operating_point_parameters": parameters,
        "comparisons": comparisons,
        "decision": decision,
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=OUTPUT))
    write_csv(out / "operating_points.csv", rows)
    write_csv(out / "comparisons.csv", [{"comparison": name, **value} for name, value in comparisons.items()])
    (out / "result.json").write_text(payload, encoding="utf-8")
    print(f"MSE＋G1 等误检：找回 {primary['recovered']}，新增漏检 {primary['collateral']}，净找回 {primary['net']}。")
    if g1_rate is not None:
        print(f"MSE＋G1 净找回率 {g1_rate:.2%}，等误检分数校正净找回率 {transfer_rate:.2%}。")
    print(f"实验判定：{decision}")
    print(f"结果目录：{out}")


if __name__ == "__main__":
    main()
