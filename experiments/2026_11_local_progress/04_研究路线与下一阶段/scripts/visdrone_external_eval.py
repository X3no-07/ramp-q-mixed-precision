"""Run the frozen VisDrone FP32 and three paired Q/DQ arms on an audited external cohort."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

import visdrone_matched_fp as replay
import visdrone_mse_calibration_size as local


ARMS = {"fp32": (None, "fp32")}
for draw in range(3):
    ARMS[f"int8_{draw + 1}"] = (draw, "q_all")
    ARMS[f"g1_{draw + 1}"] = (draw, "r_only:G1")

RECORD = np.dtype([("box", "<f8", (6,)), ("anchor", "<i4")])


def digest_json(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@contextmanager
def output_lock(directory):
    with (directory / ".evaluation.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"另一个实验正使用此结果目录：{directory}") from error
        yield  # Closing the file releases the OS lock, including after an interrupted process.


def truth_for(row, evaluated_categories):
    truth = []
    for box_key, category_key, score in (("boxes", "categories", 1), ("ignored_boxes", "ignored_categories", 0)):
        boxes = row.get(box_key, [])
        categories = row.get(category_key)
        if categories is None:
            if boxes and len(evaluated_categories) != 1:
                raise ValueError(f"{row['image_id']}: {category_key} missing")
            categories = [evaluated_categories[0]] * len(boxes)
        for box, category in zip(boxes, categories, strict=True):
            x, y, w, h = map(float, box)
            if (category not in evaluated_categories or not np.isfinite([x, y, w, h]).all()
                    or min(w, h) <= 0 or min(x + w, row["width"]) <= max(0, x)
                    or min(y + h, row["height"]) <= max(0, y)):
                raise ValueError(f"{row['image_id']}: invalid class or original-pixel bounding box")
            number = len(truth)
            truth.append({"category": int(category), "bbox_xywh": [x, y, w, h], "score": score,
                          "physical_line_zero_based": number, "target_id": f"{row['image_id']}:{number}"})
    return replay.prepare_targets(truth, row["width"], row["height"], None)


def load_calibrations(directories, frozen, external_image_hashes=()):
    if len(directories) != 3:
        raise ValueError("Expected three calibration directories")
    ranges, draws, seen_draws = [], [], set()
    for directory in map(Path, directories):
        inputs = local.core.read(directory / "inputs.json")
        result = local.core.read(directory / "result.json")
        range_path = directory / "mse_512.json"
        values = local.core.read(range_path)
        members = inputs["calibration_members"]
        identities = frozenset(r["image_sha256"] for r in members)
        maxima = values["max_abs"]
        if (inputs["bundle_sha256"] != frozen or result["status"] != "completed" or result["mode"] != "full"
                or inputs["calibration_sizes"] != [64, 512] or values["images"] != 512
                or len(identities) != 512 or len(members) != 512 or identities in seen_draws
                or len(maxima) != 88 or not all(np.isfinite(x) and x > 0 for x in maxima.values())):
            raise ValueError(f"Incompatible or repeated 512-image calibration: {directory}")
        if not identities.isdisjoint(external_image_hashes):
            raise ValueError(f"Calibration images overlap the external cohort: {directory}")
        seen_draws.add(identities)
        ranges.append(maxima)
        draws.append({"run": directory.name, "seed": inputs["seed"], "ranges_sha256": local.core.sha(range_path),
                      "members_sha256": digest_json(sorted(identities))})
    return ranges, draws


def frozen_setup(cohort, directories, categories):
    if not cohort or not categories or not set(categories) <= set(range(1, 11)):
        raise ValueError("Expected a labeled cohort and valid VisDrone class IDs")
    image_ids = set()
    image_hashes = set()
    target_count = 0
    for row in cohort:
        if (row["image_id"] in image_ids or row["sha256"] in image_hashes or not row["scene"]
                or not row["image_id"] or len(row["sha256"]) != 64 or min(row["width"], row["height"]) <= 0):
            raise ValueError(f"Invalid or duplicate external image: {row['image_id']}")
        image_ids.add(row["image_id"])
        image_hashes.add(row["sha256"])
        target_count += len(truth_for(row, categories)[0])
    if target_count == 0:
        raise ValueError("The cohort contains no positive targets in the evaluated classes")
    frozen = local.verify_bundle()
    ranges, draws = load_calibrations(directories, frozen, image_hashes)
    cohort_digest = hashlib.sha256()
    for row in cohort:
        # Predictions follow this exact order when a cutoff falls on tied scores.
        signature = {k: row[k] for k in ("image_id", "sha256", "width", "height", "scene", "boxes")}
        signature.update({k: row.get(k) for k in ("categories", "ignored_boxes", "ignored_categories")})
        cohort_digest.update(bytes.fromhex(digest_json(signature)))
    contract = {"schema": 1, "images": len(cohort), "targets": target_count, "classes": list(categories),
                "image_and_label_order_sha256": cohort_digest.hexdigest(), "draws": draws,
                "bundle_sha256": frozen, "script_sha256": local.core.sha(__file__),
                "local_engine_sha256": local.core.sha(local.__file__), "matcher_sha256": local.core.sha(replay.__file__),
                "arms": list(ARMS), "reference_threshold": replay.CONFIDENCE, "match_iou": 0.5,
                "primary": "all labeled targets, G1 - full INT8 true positives at that cohort's FP32 false-positive count",
                "runtime": {"torch": str(local.torch.__version__), "torchvision": local.torchvision.__version__,
                            "ultralytics": local.core.ultralytics.__version__},
                "scope": "local simulated activation and weight quantization, fixed weights, post-NMS class filtering"}
    return contract, ranges


def predict_chunk(prepared, engine, wrappers, scales, categories):
    records = []
    for arm, (draw, configuration) in ARMS.items():
        if configuration == "q_all":
            for wrapper, value in zip(wrappers, scales[draw], strict=True):
                wrapper.activation_scale.fill_(value)
        local.gate0.enable_configuration(wrappers, configuration)
        for index, image_id, tensor, letterbox in prepared:
            raw = engine.predict(tensor)
            _, boxes, anchors = local.candidates(raw, letterbox, image_id, arm)
            keep = np.isin(boxes[:, 5], categories)
            boxes, anchors = boxes[keep], anchors[keep]
            if not np.array_equal(raw[0, boxes[:, 5].astype(int) + 3, anchors], boxes[:, 4]):
                raise ValueError(f"Raw/NMS score mismatch at {image_id}, {arm}")
            packed = np.empty(len(boxes), dtype=RECORD)
            packed["box"], packed["anchor"] = boxes, anchors
            payload = packed.tobytes()
            records.append((arm, index, payload, hashlib.sha256(payload).digest()))
    return records


def infer_missing(db, cohort, ranges, categories, directory):
    completed = {index for index, count in db.execute("SELECT image, COUNT(*) FROM predictions GROUP BY image")
                 if count == len(ARMS)}
    missing = [index for index in range(len(cohort)) if index not in completed]
    if not missing:
        return
    print(f"本地推理：已完成 {len(completed)}/{len(cohort)} 张，每张 7 个模型配置。", flush=True)
    engine = local.LocalEngine()
    names = {name for name, _, _ in local.gate0.list_conv_modules(engine.model)}
    if not all(set(row) == names for row in ranges):
        raise ValueError("Calibration layer names differ from the frozen model")
    wrappers = local.gate0.install_qdq_wrappers(engine.model, ranges[0])
    if sum(w.group == "G1" for w in wrappers) != 6:
        raise ValueError("G1 layer membership changed")
    scales = [[max(row[w.name] / 127, 1e-12) for w in wrappers] for row in ranges]
    with local.torch.inference_mode():
        for start in range(0, len(missing), 8):
            prepared = []
            for index in missing[start:start + 8]:
                row = cohort[index]
                tensor, params, shape = engine.input(local.checked_file(Path(row["image_path"]), row["sha256"]))
                if tuple(shape) != (row["height"], row["width"]):
                    raise ValueError(f"Decoded image dimensions changed: {row['image_id']}")
                prepared.append((index, row["image_id"], tensor, params))
            records = predict_chunk(prepared, engine, wrappers, scales, categories)
            # Atomic across all seven arms. SQLite rolls back an interrupted batch.
            with db:
                db.executemany("INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?)", records)
            done = len(completed) + start + len(prepared)
            if start % 64 == 0 or done == len(cohort):
                local.save_json(directory / "status.json", {"status": "running", "stage": "inference",
                                "completed_images": done, "images": len(cohort)})
                print(f"本地推理 {done}/{len(cohort)}，已保存 {done * len(ARMS)} 份预测。", flush=True)


def read_arm(db, arm, cohort, targets):
    entries = []
    cursor = db.execute("SELECT image, payload, checksum FROM predictions WHERE arm=? ORDER BY image", (arm,))
    for index, (stored, payload, checksum) in enumerate(cursor):
        if stored != index or index >= len(cohort) or hashlib.sha256(payload).digest() != checksum:
            raise ValueError(f"Invalid prediction checkpoint at {arm}, {stored}")
        data = np.frombuffer(payload, dtype=RECORD)
        boxes, anchors = data["box"], data["anchor"]
        row = cohort[index]
        positives, ignored = targets[index]
        entries.append(replay.prepare_detections(boxes, anchors, boxes[:, 4].astype(np.float32),
                                                 positives, ignored, row["width"], row["height"], None))
    if len(entries) != len(cohort):
        raise ValueError(f"Incomplete prediction checkpoint for {arm}")
    return entries


def point_counts(point):
    return {"hits": int(sum(np.count_nonzero(h) for h in point.hits)),
            "fp": int(point.fp.sum()), "detections": int(point.counts.sum())}


def score_all(db, cohort, categories, directory, signature):
    targets = [truth_for(row, categories) for row in cohort]
    offsets = np.r_[0, np.cumsum([len(p) for p, _ in targets])]
    models, masks = {}, {}
    for arm in ARMS:
        print(f"评估 {arm} 的固定门槛及等误报结果。", flush=True)
        entries = read_arm(db, arm, cohort, targets)
        scores = [item.scores for item in entries]
        fixed = replay.evaluate(entries, scores, [replay.CONFIDENCE] * len(entries))
        if arm == "fp32":
            budget = int(fixed.fp.sum())
            threshold, matched = {"cutoff": replay.CONFIDENCE, "tie_prefix": None}, fixed
        else:
            threshold, matched = replay.match_false_positives(entries, scores, budget)
        masks[arm] = np.concatenate(matched.hits)
        models[arm] = {"fixed": point_counts(fixed), "matched": dict(point_counts(matched), **threshold)}
        del entries, scores, fixed, matched
    eligible = int(offsets[-1])
    reference = masks["fp32"]
    comparisons, gains, losses = [], [], []
    for i in range(1, 4):
        baseline, restored = f"int8_{i}", f"g1_{i}"
        base_fp, g1_fp = models[baseline]["matched"]["fp"], models[restored]["matched"]["fp"]
        row = {"draw_index": i, "int8_fp": base_fp, "g1_fp": g1_fp, "exact_fp_budget": base_fp == g1_fp == budget}
        if row["exact_fp_budget"]:
            gain = ~masks[baseline] & masks[restored]
            loss = masks[baseline] & ~masks[restored]
            gains.append(gain)
            losses.append(loss)
            row.update(all_gained=int(gain.sum()), all_lost=int(loss.sum()), delta_hits=int(gain.sum()-loss.sum()),
                       fp32_hit_gained=int((reference & gain).sum()), fp32_hit_lost=int((reference & loss).sum()))
            print(f"第 {i} 组：误报 {budget:,}，恢复 G1 后总检出变化 {row['delta_hits']:+d}", flush=True)
        else:
            print(f"第 {i} 组误报未配平：{base_fp} / {g1_fp}，目标 {budget}。", flush=True)
        comparisons.append(row)
    repeat = None
    if len(gains) == 3:
        always_gained, always_lost = np.logical_and.reduce(gains), np.logical_and.reduce(losses)
        repeat = {"all_three_gained": int(always_gained.sum()), "all_three_lost": int(always_lost.sum()),
                  "fp32_hit_all_three_gained": int((reference & always_gained).sum()),
                  "fp32_hit_all_three_lost": int((reference & always_lost).sum())}
        print(f"三组均找回 {always_gained.sum()} 个，三组均丢失 {always_lost.sum()} 个。", flush=True)
    temporary = directory / "target_hits.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, image_ids=[row["image_id"] for row in cohort],
                            offsets=offsets, contract_sha256=signature, **masks)
    masks_path = directory / "target_hits.npz"
    temporary.replace(masks_path)
    return {"status": "completed", "contract_sha256": signature, "images": len(cohort),
            "scene_image_counts": dict(Counter(row["scene"] for row in cohort)), "eligible_targets": eligible,
            "evaluated_categories": list(categories), "fp32_budget": budget, "model_forwards": len(cohort)*len(ARMS),
            "training_updates": 0, "models": models, "comparisons": comparisons, "repeatability": repeat,
            "target_hits_sha256": local.core.sha(masks_path)}


def run_external(cohort, calibration_dirs, output, *, evaluated_categories=(4,)):
    """Use original-pixel top-left xywh boxes and parallel 1-based VisDrone categories."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    categories = tuple(sorted(set(evaluated_categories)))
    with output_lock(directory):
        contract, ranges = frozen_setup(cohort, calibration_dirs, categories)
        signature = digest_json(contract)
        contract_path = directory / "contract.json"
        if contract_path.exists() and digest_json(local.core.read(contract_path)) != signature:
            raise ValueError(f"实验输入或代码已改变，原目录保存的是另一份协议：{directory}")
        local.save_json(contract_path, contract)
        result_path, status_path = directory / "result.json", directory / "status.json"
        mask_path = directory / "target_hits.npz"
        if status_path.exists() and result_path.exists() and mask_path.exists():
            status = local.core.read(status_path)
            if status.get("result_sha256") == local.core.sha(result_path):
                report = local.core.read(result_path)
                if report.get("contract_sha256") == signature and report.get("target_hits_sha256") == local.core.sha(mask_path):
                    print(f"复用已完成的结果：{result_path}", flush=True)
                    return report
        stage = "inference"
        try:
            local.save_json(status_path, {"status": "running", "stage": stage, "images": len(cohort)})
            with closing(sqlite3.connect(directory / "predictions.sqlite3")) as db:
                with db:
                    db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT PRIMARY KEY)")
                    db.execute("CREATE TABLE IF NOT EXISTS predictions (arm TEXT, image INTEGER, payload BLOB NOT NULL,"
                               " checksum BLOB NOT NULL, PRIMARY KEY (arm, image)) WITHOUT ROWID")
                    previous = db.execute("SELECT signature FROM metadata").fetchall()
                    if previous and previous != [(signature,)]:
                        raise ValueError("Prediction checkpoint belongs to a different cohort or model")
                    db.execute("INSERT OR IGNORE INTO metadata VALUES (?)", (signature,))
                infer_missing(db, cohort, ranges, categories, directory)
                stage = "equal_fp"
                local.save_json(status_path, {"status": "running", "stage": stage, "images": len(cohort)})
                report = score_all(db, cohort, categories, directory, signature)
            local.save_json(result_path, report)
            local.save_json(status_path, {"status": "completed", "images": len(cohort),
                                         "result_sha256": local.core.sha(result_path)})
            return report
        except BaseException as error:
            local.save_json(status_path, {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                         "stage": stage, "error_type": type(error).__name__, "error": str(error)})
            raise
