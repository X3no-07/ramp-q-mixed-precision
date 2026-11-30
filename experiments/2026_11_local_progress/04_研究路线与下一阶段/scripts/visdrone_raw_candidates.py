"""Trace targets without a post-NMS candidate through the archived YOLO head outputs."""

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
import io
import json
import zipfile

import numpy as np

import visdrone_matched_fp as replay


class Stage(IntEnum):
    GEOMETRY = 0
    IGNORE = 1
    CATEGORY = 2
    SCORE = 3
    POSTPROCESS = 4
    RETAINED = 5


@dataclass
class Candidates:
    xywh: np.ndarray
    clipped: np.ndarray
    categories: np.ndarray
    scores: np.ndarray
    retained: np.ndarray


def restore_anchors(raw, letterbox, saved_boxes, saved_anchors, width, height):
    if (raw.shape != (14, 8400) or raw.dtype != np.float32 or not np.isfinite(raw).all()
            or letterbox["orig_shape"] != [height, width]):
        raise ValueError("Invalid raw output or letterbox dimensions")
    ratio = np.asarray(letterbox["ratio"], dtype=np.float64)
    pad = np.array([letterbox["left"], letterbox["top"]])
    if ratio.shape != (2,) or not np.all(np.isfinite(ratio) & (ratio > 0)):
        raise ValueError("Invalid letterbox ratio")
    # Ultralytics converts center/size to corners before the frozen float64 inverse letterbox.
    center = raw[:2].T
    half_size = raw[2:4].T / np.float32(2)
    low = ((center - half_size).astype(np.float64) - pad) / ratio
    high = ((center + half_size).astype(np.float64) - pad) / ratio
    size = high - low
    xywh = np.column_stack((low, size))
    clipped = np.clip(np.column_stack((low, low + size)), 0, (width, height, width, height))
    categories = raw[4:].argmax(axis=0) + 1
    scores = raw[3 + categories, np.arange(raw.shape[1])]
    if (not np.issubdtype(saved_anchors.dtype, np.integer)
            or saved_anchors.ndim != 1 or np.any((saved_anchors < 0) | (saved_anchors >= len(scores)))
            or len(np.unique(saved_anchors)) != len(saved_anchors)):
        raise ValueError("Invalid retained anchor IDs")
    reconstructed = np.column_stack((xywh[saved_anchors], scores[saved_anchors], categories[saved_anchors]))
    if not np.array_equal(reconstructed, saved_boxes):
        raise ValueError("Raw coordinates, category or score disagree with the archived NMS survivors")
    retained = np.zeros(len(scores), dtype=bool)
    retained[saved_anchors] = True
    return Candidates(xywh, clipped, categories, scores, retained)


def first_missing_stage(candidates, positive, width, height, integral):
    target, target_box = positive
    overlap = replay.overlap_matrix(candidates.clipped, np.array([target_box]))[:, 0]
    indexes = np.flatnonzero(overlap >= 0.5)
    if not indexes.size:
        return Stage.GEOMETRY
    if integral is not None:
        indexes = np.array([i for i in indexes if replay.reference.raster_ignore_fraction(
            candidates.xywh[i].tolist(), integral, width, height,
        ) < 0.5], dtype=np.intp)
        if not indexes.size:
            return Stage.IGNORE
    indexes = indexes[candidates.categories[indexes] == target["category"]]
    if not indexes.size:
        return Stage.CATEGORY
    indexes = indexes[candidates.scores[indexes] > np.float32(replay.NMS_FLOOR)]
    if not indexes.size:
        return Stage.SCORE
    return Stage.RETAINED if candidates.retained[indexes].any() else Stage.POSTPROCESS


def trace_targets(run_dirs, members, gain_mask, loss_mask, target_counts):
    if (len(target_counts) != len(members) or len(gain_mask) != int(np.sum(target_counts))
            or len(loss_mask) != len(gain_mask) or np.any(gain_mask & loss_mask)):
        raise ValueError("Inconsistent target masks for raw tracing")
    boundaries = np.r_[0, np.cumsum(target_counts)]
    cohort = gain_mask | loss_mask
    selected_images = [i for i in range(len(members)) if cohort[boundaries[i]:boundaries[i + 1]].any()]
    # Store only the small selected cohorts, indexed by immutable annotation IDs.
    stages = {"int8_large": {}, "g1_large": {}}
    print("原始框追踪：按位置、忽略区域、第一类别、分数、最终保留顺序检查。", flush=True)
    with zipfile.ZipFile(replay.BUNDLE / "assets" / "testdev.zip") as labels:
        for run in run_dirs:
            inputs = json.loads((run / "inputs.json").read_bytes())
            arm_names = list(inputs["arms"])
            records = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(records) != len(members):
                raise ValueError(f"Prediction manifest length differs: {run}")
            for image_index in selected_images:
                record, member = records[image_index], members[image_index]
                image_id = member["image_id"]
                width, height = member["width"], member["height"]
                annotation = labels.read(member["annotation"])
                payload = (run / record["path"]).read_bytes()
                if (record["image_id"] != image_id or len(payload) != record["bytes"]
                        or sha256(payload).hexdigest() != record["sha256"]
                        or sha256(annotation).hexdigest() != member["annotation_sha256"]):
                    raise ValueError(f"Archive identity differs for {image_id} in {run}")
                gt = replay.reference.parse_ground_truth(annotation.decode("utf-8-sig"), image_id)
                integral = replay.reference._ignore_integral(gt, width, height)
                positives, _ = replay.prepare_targets(gt, width, height, integral)
                start, stop = boundaries[image_index:image_index + 2]
                with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
                    if (len(positives) != stop - start
                            or saved["target_ids"].tolist() != [target["target_id"] for target, _ in positives]):
                        raise ValueError(f"Target IDs differ for {image_id}")
                    raw, offsets = saved["raw"], saved["offsets"]
                    boxes, anchors = saved["boxes"], saved["anchors"]
                    if (raw.shape != (len(arm_names), 14, 8400) or offsets.shape != (len(arm_names) + 1,)
                            or offsets[0] != 0 or offsets[-1] != len(anchors) or len(anchors) != len(boxes)
                            or np.any(np.diff(offsets) < 0)):
                        raise ValueError(f"Invalid archive layout for {image_id}")
                    for arm, results in stages.items():
                        slot = arm_names.index(arm)
                        region = slice(offsets[slot], offsets[slot + 1])
                        candidates = restore_anchors(raw[slot], record["letterbox"], boxes[region],
                                                     anchors[region], width, height)
                        for local in np.flatnonzero(cohort[start:stop]):
                            target_id = positives[local][0]["target_id"]
                            stage = first_missing_stage(candidates, positives[local], width, height, integral)
                            expected_missing_arm = "int8_large" if gain_mask[start + local] else "g1_large"
                            should_retain = arm != expected_missing_arm
                            if (stage == Stage.RETAINED) != should_retain:
                                raise ValueError(f"Raw trace disagrees with post-NMS replay: {run.name}, {arm}, {target_id}")
                            if arm == expected_missing_arm:
                                results.setdefault(target_id, []).append(stage)
    descriptions = ("原始框位置均未达标（IoU < 0.5）", "位置达标的框均被忽略区域规则排除",
                    "剩余框的第一类别均不对", "正确类别的框均未超过 0.001 分数下限",
                    "有合格原始框，经过 NMS 和输出数量限制后未保留")
    for arm, mask, title in (("int8_large", gain_mask, "G1 稳定找回，在纯 INT8 中追踪"),
                             ("g1_large", loss_mask, "G1 稳定丢失，在 G1 中追踪")):
        results = stages[arm]
        if len(results) != np.count_nonzero(mask) or any(len(seq) != len(run_dirs) for seq in results.values()):
            raise ValueError(f"Raw trace target cohort incomplete for {arm}")
        table = np.array(list(results.values()), dtype=int).reshape(len(results), len(run_dirs))
        print(f"{title}（{len(results)} 个目标）")
        for stage, text in enumerate(descriptions):
            matches = table == stage
            counts = " / ".join(str(n) for n in matches.sum(axis=0))
            print(f"  {text}：各轮 {counts}，三轮均如此 {matches.all(axis=1).sum()}")
        print(f"  三轮最先未通过的步骤不一致：{(table != table[:, :1]).any(axis=1).sum()}")
