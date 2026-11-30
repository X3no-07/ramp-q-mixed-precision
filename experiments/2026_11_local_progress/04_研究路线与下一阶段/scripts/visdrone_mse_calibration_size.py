"""Local nested MSE calibration-size experiment on the frozen VisDrone detector."""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import zipfile

import numpy as np

import visdrone_matched_fp as replay

sys.path.insert(0, str(replay.BUNDLE))
import core
import torchvision  # Select the same CPU NMS implementation as Report 95.

torch = core.torch
gate0 = core.gate0
REFERENCE = replay.reference
RESEARCH = replay.STAGE.parent
GATE1 = RESEARCH / "03_Gate1_VisDrone验证" / "artifacts" / "gate1"
PREPARED = GATE1 / "20261022_preparation" / "prepared_v2"
REFINED_POOL = GATE1 / "20261022_split_refinement" / "split_plan_v1" / "splits" / "calibration_pool.txt"
HISTORICAL = GATE1 / "20261026_intervention_training_pilot_v1" / "contract.json"
OUTPUT = replay.STAGE / "artifacts" / "visdrone_mse_calibration_size"
HISTORICAL_EXTENSION_SEED = 20261123
ARMS = {
    "fp32": (None, "fp32"),
    "int8_small": (0, "q_all"),
    "g1_small": (0, "r_only:G1"),
    "int8_large": (1, "q_all"),
    "g1_large": (1, "r_only:G1"),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_bundle():
    manifest = core.read(replay.BUNDLE / "manifest.json")["files"]
    names = (
        "core.py", "lib/gate0.py", "lib/gate1_ignore_aware_evaluation.py",
        "lib/qualify_gate1_float_baseline.py", "task.json", "assets/architecture.json",
        "assets/state.pt", "assets/mse.json", "assets/testdev.zip",
    )
    for name in names:
        path = replay.BUNDLE / name
        expected = manifest[name]
        require(path.stat().st_size == expected["bytes"] and core.sha(path) == expected["sha256"],
                f"Frozen input changed: {name}")
    return {name: manifest[name]["sha256"] for name in names}


def calibration_members(redraw_seed=None):
    by_name = {
        member["filename"]: member
        for line in (PREPARED / "image_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if (member := json.loads(line))["source_split"] == "train"
    }
    pool = [
        Path(line.strip()).name for line in
        REFINED_POOL.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    require(len(pool) == len(set(pool)) == 689 and set(pool) <= set(by_name),
            "Refined calibration pool does not match the prepared training images")
    if redraw_seed is None:
        original = core.read(HISTORICAL)["calibration_members"]
        names = [Path(row["image_path"]).name for row in original]
        require(len(names) == len(set(names)) == 64 and set(names) <= set(pool),
                "Historical 64 images are not all in the calibration pool")
        require(all(row["image_sha256"] == by_name[name]["image_sha256"]
                    for row, name in zip(original, names, strict=True)),
                "Historical calibration image identity changed")
        rng = random.Random(HISTORICAL_EXTENSION_SEED)
        names += rng.sample(sorted(set(pool) - set(names)), 448)
    else:
        names = random.Random(redraw_seed).sample(sorted(pool), 512)
    result = [by_name[name] for name in names]
    require(len({row["image_sha256"] for row in result}) == 512, "Duplicate calibration image content")
    return result


class LocalEngine(core.Engine):
    """Use the frozen input transform and detector on the verified local runtime."""

    def __init__(self):
        require(torch.__version__ == "2.10.0+cu128" and torchvision.__version__ == "0.25.0+cu128"
                and core.ultralytics.__version__ == "8.4.142", "Local torch/torchvision/Ultralytics mismatch")
        require(torch.cuda.is_available() and "RTX 5060" in torch.cuda.get_device_name(0),
                "The local RTX 5060 is unavailable")
        self.device = torch.device("cuda:0")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.letterbox = core.LetterBox(
            (640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32,
            padding_value=114, interpolation=core.cv2.INTER_LINEAR,
        )
        arch = core.read(replay.BUNDLE / "assets" / "architecture.json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = core.DetectionModel(arch["cfg"], ch=3, nc=10, verbose=False)
        state = torch.load(replay.BUNDLE / "assets" / "state.pt", map_location="cpu", weights_only=True)["state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model.names = dict(enumerate(arch["names"]))
        self.model.float().eval().requires_grad_(False).to(self.device)
        require(sum(isinstance(layer, torch.nn.BatchNorm2d) for layer in self.model.modules()) == 81,
                "Report 95 unfused architecture mismatch")
        require(len(gate0.list_conv_modules(self.model)) == 88, "Convolution map mismatch")

    def predict(self, tensor):
        result = self.model(tensor)[0].detach().cpu().numpy()
        require(result.shape == (1, 14, 8400) and result.dtype == np.float32 and np.isfinite(result).all(),
                "Unexpected raw detector output")
        return result


def checked_file(path, digest):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, f"Input image changed: {path}")
    return blob


def calibrate(engine, members, sizes):
    modules = gate0.list_conv_modules(engine.model)
    saturation_maxima = []
    collector = gate0.ActivationCollector(engine.model)
    try:
        for index, row in enumerate(members, 1):
            tensor, _, shape = engine.input(checked_file(PREPARED / row["image_path"], row["image_sha256"]))
            require(tuple(shape) == (row["height"], row["width"]), "Calibration image shape mismatch")
            engine.model(tensor)
            if index in sizes:
                saturation_maxima.append(dict(collector.max_abs))
            if index % 64 == 0 or index == len(members):
                print(f"校准范围采集 {index}/{len(members)}", flush=True)
    finally:
        collector.close()
    module_names = [name for name, _, _ in modules]
    require(len(saturation_maxima) == 2 and all(set(maxima) == set(module_names)
            and all(np.isfinite(value) and value >= 0 for value in maxima.values())
            for maxima in saturation_maxima), "Incomplete or invalid activation maxima")

    # Match the historical MSE algorithm. Transfer each image's regularly
    # sampled layer activations together to avoid 88 CPU/GPU synchronizations.
    hist = [{name: np.zeros(4096, dtype=np.int64) for name in module_names} for _ in sizes]
    observations = [Counter() for _ in sizes]
    samples = {}

    def capture(name):
        def observe(_layer, args):
            require(name not in samples, f"Convolution executed twice for one image: {name}")
            values = args[0].detach().reshape(-1)
            step = max(1, (values.numel() + 32767) // 32768)
            samples[name] = values[::step].abs().float()
        return observe

    handles = [layer.register_forward_pre_hook(capture(name)) for name, layer, _ in modules]
    try:
        for index, row in enumerate(members, 1):
            tensor, _, _ = engine.input(checked_file(PREPARED / row["image_path"], row["image_sha256"]))
            samples.clear()
            engine.model(tensor)
            require(set(samples) == set(module_names), "Calibration convolution coverage mismatch")
            sampled = torch.cat([samples[name] for name in module_names]).cpu().numpy().astype(np.float64)
            offset = 0
            for name in module_names:
                count = samples[name].numel()
                values = sampled[offset:offset + count]
                offset += count
                observed_maximum = float(values.max(initial=0))
                for slot, size in enumerate(sizes):
                    if index <= size:
                        maximum = max(float(saturation_maxima[slot][name]), 1e-12)
                        require(observed_maximum <= maximum * (1 + 1e-6), f"Activation range changed: {name}")
                        bins = np.minimum((values / maximum * 4096).astype(np.int64), 4095)
                        hist[slot][name] += np.bincount(bins, minlength=4096)
                        observations[slot][name] += 1
            if index % 64 == 0 or index == len(members):
                print(f"MSE 直方图 {index}/{len(members)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    ranges = []
    fractions = np.linspace(0.2, 1.0, 33)
    for slot, size in enumerate(sizes):
        selected, details = {}, {}
        for name, count in hist[slot].items():
            total = int(count.sum())
            require(observations[slot][name] == size and total > 0, f"Missing calibration observations: {name}")
            maximum = max(float(saturation_maxima[slot][name]), 1e-12)
            centers = (np.arange(4096) + 0.5) * maximum / 4096
            errors = []
            for fraction in fractions:
                scale = max(maximum * fraction / 127, 1e-12)
                quantized = np.clip(np.rint(centers / scale), -127, 127) * scale
                errors.append(float(np.sum(count * (centers - quantized) ** 2) / total))
            best = min(range(len(errors)), key=lambda index: (errors[index], -index))
            selected[name] = float(maximum * fractions[best])
            details[name] = {
                "observed_max_abs": maximum, "ratio": float(fractions[best]),
                "MSE": errors[best], "maxabs_MSE": errors[-1], "sampled_values": total,
                "images": observations[slot][name],
            }
        ranges.append({"images": size, "max_abs": selected, "details": details, "labels_read": False})
    return ranges


def candidates(raw, params, image_id, arm):
    detections, indexes = core.Q.guarded_nms(core.non_max_suppression, torch.from_numpy(raw))
    predictions, _ = core.Q.restored_predictions(
        detections[0].numpy(), indexes[0].numpy(), params, image_id, arm,
    )
    predictions.sort(key=lambda row: (-row["score"], row["nms_input_order"]))
    boxes = np.array([
        row["bbox_xywh"] + [row["score"], row["category"]] for row in predictions
    ], dtype=np.float64).reshape(-1, 6)
    anchors = np.array([row["raw_anchor_index"] for row in predictions], dtype=np.int64)
    return predictions, boxes, anchors


def infer(engine, ranges, members, out, smoke):
    calibration_ranges = [row["max_abs"] for row in ranges]
    wrappers = gate0.install_qdq_wrappers(engine.model, calibration_ranges[0])
    require(sum(wrapper.group == "G1" for wrapper in wrappers) == 6, "G1 module count mismatch")
    scales = [
        [max(layer_ranges[wrapper.name] / 127, 1e-12) for wrapper in wrappers]
        for layer_ranges in calibration_ranges
    ]
    entries = {arm: [] for arm in ARMS}
    base_hits, base_fp, base_counts = [], [], []
    predictions_dir = out / "per_image"
    predictions_dir.mkdir()
    records = []
    target_total = 0
    zip_path = replay.BUNDLE / "assets" / "testdev.zip"
    with zipfile.ZipFile(zip_path) as archive, (out / "predictions.jsonl").open("x", encoding="utf-8") as manifest:
        for index, row in enumerate(members, 1):
            started = time.perf_counter()
            blob, annotation = archive.read(row["image"]), archive.read(row["annotation"])
            require(hashlib.sha256(blob).hexdigest() == row["image_sha256"] and
                    hashlib.sha256(annotation).hexdigest() == row["annotation_sha256"],
                    f"Test-dev image or annotation changed: {row['image_id']}")
            image_id = row["image_id"]
            tensor, params, (height, width) = engine.input(blob)
            require((height, width) == (row["height"], row["width"]), f"Evaluation image shape mismatch: {image_id}")
            gt = REFERENCE.parse_ground_truth(annotation.decode("utf-8-sig"), image_id)
            integral = REFERENCE._ignore_integral(gt, width, height)
            positives, ignored = replay.prepare_targets(gt, width, height, integral)
            target_ids = [target["target_id"] for target, _ in positives]
            target_total += len(target_ids)
            raw_rows, box_rows, anchor_rows, hit_rows, fp_rows, offsets = [], [], [], [], [], [0]
            active_scale = None
            for arm, (scale_slot, configuration) in ARMS.items():
                if scale_slot is not None and scale_slot != active_scale:
                    for wrapper, scale in zip(wrappers, scales[scale_slot], strict=True):
                        wrapper.activation_scale.fill_(scale)
                    active_scale = scale_slot
                gate0.enable_configuration(wrappers, configuration)
                raw = engine.predict(tensor)
                if smoke and index == 1:
                    require(np.array_equal(raw, engine.predict(tensor)), f"Repeated local inference differs: {arm}")
                predictions, boxes, anchors = candidates(raw, params, image_id, arm)
                class_indexes = boxes[:, 5].astype(np.int32)
                scores = raw[0, class_indexes + 3, anchors]
                require(np.array_equal(scores, boxes[:, 4]), f"Saved detector score mismatch: {image_id} {arm}")
                entry = replay.prepare_detections(
                    boxes, anchors, scores, positives, ignored, width, height, integral,
                )
                selected = scores >= replay.CONFIDENCE
                hits, fp = entry.match(selected)
                if smoke or index in {1, len(members)}:
                    reference = REFERENCE.match_project_targets(gt, predictions, width, height)
                    require([target["target_id"] for target in reference["targets"]] == target_ids
                            and hits.tolist() == [target["hit"] for target in reference["targets"]]
                            and fp == reference["counts"]["false_positive_detections"],
                            f"Fixed-threshold replay diverged: {image_id} {arm}")
                entries[arm].append(entry)
                if arm == "fp32":
                    base_hits.append(hits)
                    base_fp.append(fp)
                    base_counts.append(np.count_nonzero(selected))
                raw_rows.append(raw[0])
                box_rows.append(boxes)
                anchor_rows.append(anchors)
                hit_rows.append(hits)
                fp_rows.append(fp)
                offsets.append(offsets[-1] + len(boxes))
            output = predictions_dir / f"{index - 1:04d}.npz"
            temp = output.with_suffix(".npz.tmp")
            with temp.open("xb") as stream:
                np.savez(
                    stream, raw=np.stack(raw_rows), boxes=np.concatenate(box_rows),
                    anchors=np.concatenate(anchor_rows), offsets=np.array(offsets),
                    hits=np.stack(hit_rows), fp=np.array(fp_rows), target_ids=np.array(target_ids),
                )
            temp.replace(output)
            record = {
                "image_id": image_id, "path": output.relative_to(out).as_posix(),
                "sha256": core.sha(output), "bytes": output.stat().st_size,
                "letterbox": params, "elapsed_seconds": time.perf_counter() - started,
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            manifest.flush()
            records.append(record)
            if index % 25 == 0 or index == len(members):
                print(f"本机推理 {index}/{len(members)}，累计 {index * len(ARMS)} 次前向", flush=True)
    return entries, replay.Evaluation(base_hits, np.array(base_fp), np.array(base_counts)), records, target_total


def compare_sizes(entries, float_point, members, sizes, smoke):
    budget = int(float_point.fp.sum())
    operating = {"fp32": {"cutoff": replay.CONFIDENCE, "tie_prefix": None}}
    points = {"fp32": float_point}
    for arm in ARMS:
        if arm == "fp32":
            continue
        candidates = entries[arm]
        operating[arm], points[arm] = replay.match_false_positives(
            candidates, [item.scores for item in candidates], budget,
        )
    prefixes = [Path(row["image_id"]).name.split("_")[0] for row in members]
    units = np.unique(prefixes, return_inverse=True)[1]
    comparisons = []
    for name, size in zip(("small", "large"), sizes, strict=True):
        baseline, restored = points[f"int8_{name}"], points[f"g1_{name}"]
        result = replay.compare(float_point, baseline, restored, units)
        result["calibration_images"] = size
        result["equal_fp"] = result["baseline_fp"] == result["candidate_fp"] == budget
        comparisons.append(result)
    models = [
        {"arm": arm, "fp": int(point.fp.sum()), "hits": int(sum(np.count_nonzero(hits) for hits in point.hits)),
         "detections": int(point.counts.sum()), **operating[arm]}
        for arm, point in points.items()
    ]
    result = comparisons[-1]
    rate = result["net_recovery_fraction"]
    lower = result["prefix_bootstrap_ci95"][0]
    if smoke:
        decision = "小样本流程检查完成"
    elif not all(row["equal_fp"] for row in comparisons):
        decision = "至少一组没有精确对齐误检预算，保留实际数值"
    elif rate is not None and rate >= 0.30 and lower is not None and lower > 0:
        decision = "换校准样本复核，并加入其他模块对照"
    elif rate is not None and rate < 0.10:
        decision = "优先追踪剩余漏检的分数、定位与类别"
    else:
        decision = "先复核校准样本抽取的影响"
    return budget, models, comparisons, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run an 8-vs-16-image calibration smoke check")
    parser.add_argument("--redraw-seed", type=int, help="Draw a fresh ordered set of 512 with its first 64 as the small set")
    args = parser.parse_args()
    bundle_ids = verify_bundle()
    calibration = calibration_members(args.redraw_seed)
    task = core.read(replay.BUNDLE / "task.json")
    members = task["members"]
    require(len(members) == 1610, "Unexpected evaluation cohort size")
    sizes = (8, 16) if args.smoke else (64, 512)
    if args.smoke:
        # Exercise both the small set and the extension.
        calibration = calibration[:8] + calibration[64:72]
        members = [members[index] for index in (0, 325, 640, 1070)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode = "smoke" if args.smoke else "full"
    out = Path(tempfile.mkdtemp(prefix=f"{stamp}_{mode}_", dir=OUTPUT))
    status_path = out / "status.json"
    save_json(status_path, {"status": "running", "stage": "calibration"})
    print(f"结果目录：{out}", flush=True)
    try:
        engine = LocalEngine()
        save_json(out / "inputs.json", {
            "mode": mode, "bundle_sha256": bundle_ids,
            "seed": HISTORICAL_EXTENSION_SEED if args.redraw_seed is None else args.redraw_seed,
            "sampling": "historical_64_plus_448" if args.redraw_seed is None else "fresh_nested_draw",
            "script_sha256": core.sha(__file__), "evaluator_sha256": core.sha(replay.__file__),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "ultralytics": core.ultralytics.__version__, "gpu": torch.cuda.get_device_name(0),
            "calibration_pool_sha256": core.sha(REFINED_POOL),
            "calibration_sizes": sizes, "calibration_members": calibration,
            "evaluation_image_ids": [row["image_id"] for row in members], "arms": ARMS,
        })
        with torch.inference_mode():
            ranges = calibrate(engine, calibration, sizes)
            for result in ranges:
                save_json(out / f"mse_{result['images']}.json", result)
            save_json(status_path, {"status": "running", "stage": "inference", "images": len(members)})
            entries, float_point, records, targets = infer(engine, ranges, members, out, args.smoke)
        require(len(records) == len(members) and all(len(items) == len(members) for items in entries.values()),
                "Incomplete prediction cohort")
        require(args.smoke or targets == 74707, "Unexpected test-dev eligible target count")
        save_json(status_path, {"status": "running", "stage": "equal_fp", "images": len(records)})
        budget, models, comparisons, decision = compare_sizes(entries, float_point, members, sizes, args.smoke)
        report = {
            "status": "completed", "mode": mode, "images": len(records), "eligible_targets": targets,
            "calibration_forwards": 2 * len(calibration), "evaluation_forwards": len(records) * len(ARMS),
            "smoke_repeat_forwards": len(ARMS) if args.smoke else 0, "training_updates": 0,
            "scope": "Local CUDA Q/DQ simulation; exploratory VisDrone test-dev target matching.",
            "fp32_budget": budget, "models": models, "comparisons": comparisons, "decision": decision,
        }
        replay.write_csv(out / "operating_points.csv", models)
        replay.write_csv(out / "comparisons.csv", comparisons)
        save_json(out / "result.json", report)
        save_json(status_path, {"status": "completed", "images": len(records)})
        print(f"本地 FP32 误检基准：{budget:,}", flush=True)
        if not args.smoke and all(model["fp"] == budget for model in models):
            hits = {model["arm"]: model["hits"] for model in models}
            print(f"相同误报下，纯 INT8 从 64 张换到 512 张，总检出变化："
                  f"{hits['int8_large'] - hits['int8_small']:+d}", flush=True)
            print(f"相同误报下，512 张时恢复 G1，总检出变化："
                  f"{hits['g1_large'] - hits['int8_large']:+d}", flush=True)
        for row in comparisons:
            fraction = row["net_recovery_fraction"]
            rate = f"{fraction:.2%}" if fraction is not None else "无分母"
            print(f"{row['calibration_images']} 张 MSE：误检 {row['baseline_fp']} / {row['candidate_fp']}，"
                  f"找回 {row['recovered']}，新增漏检 {row['collateral']}，净找回 {row['net']}（{rate}）", flush=True)
        print(decision, flush=True)
    except BaseException as error:
        stage = core.read(status_path).get("stage")
        save_json(status_path, {"status": "failed", "stage": stage, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
