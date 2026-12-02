"""Run the frozen 350-image calibration experiment on the local CUDA GPU."""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

SNAPSHOT = Path(__file__).resolve().parents[1]
STAGE = Path(os.environ.get("RAMPQ_GATE0_STAGE", SNAPSHOT)).resolve()
sys.path.insert(0, str(SNAPSHOT / "src"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def coco_score(coco, detections, destination):
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    if not detections:
        raise ValueError("Unexpectedly empty complete detection stream")
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = COCOeval(coco, coco.loadRes(detections), "bbox")
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    result = {name: (float(evaluator.stats[index] * 100) if evaluator.stats[index] >= 0 else None)
              for name, index in (("AP", 0), ("AP50", 1), ("AP75", 2), ("AP_small", 3), ("AP_medium", 4), ("AP_large", 5))}
    cache = {}
    image_ids = evaluator.params.imgIds
    records = {(record["category_id"], tuple(record["aRng"]), record["image_id"]): record
               for record in evaluator.evalImgs if record is not None}
    for category in evaluator.params.catIds:
        for area_name, area in zip(("all", "small"), evaluator.params.areaRng[:2]):
            scores, matches, ignored, image_indices, positives = [], [], [], [], []
            for index, image_id in enumerate(image_ids):
                record = records.get((category, tuple(area), image_id))
                positives.append(0 if record is None else int(np.count_nonzero(record["gtIgnore"] == 0)))
                if record is None:
                    continue
                count = min(100, len(record["dtScores"]))
                scores.extend(record["dtScores"][:count])
                matches.append(record["dtMatches"][:, :count] > 0)
                ignored.append(record["dtIgnore"][:, :count])
                image_indices.extend([index] * count)
            key = f"{area_name}_c{category}"
            cache[key + "_scores"] = np.asarray(scores, dtype=np.float64)
            cache[key + "_matches"] = np.concatenate(matches, axis=1) if matches else np.zeros((10, 0), dtype=bool)
            cache[key + "_ignore"] = np.concatenate(ignored, axis=1) if ignored else np.zeros((10, 0), dtype=bool)
            cache[key + "_images"] = np.asarray(image_indices, dtype=np.int32)
            cache[key + "_positives"] = np.asarray(positives, dtype=np.int32)
    np.savez_compressed(destination / "ap_cache.npz", **cache)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["YOLO_CONFIG_DIR"] = str(output / "runtime_settings")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(output / "runtime"))
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from pycocotools.coco import COCO
    import gate0
    import strong_calibration as calibration

    if ultralytics.__version__ != "8.4.142":
        raise ValueError("This development run requires Ultralytics 8.4.142")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20261103)
    np.random.seed(20261103)
    device = torch.device("cuda:0")
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if sha(protocol["model"]) != protocol["model_sha256"]:
        raise ValueError("Checkpoint identity changed")
    data_root = Path(protocol["dataset_root"])
    for name, identity in protocol["inputs"].items():
        if sha(data_root / name) != identity["sha256"]:
            raise ValueError(f"Frozen image/label identity changed: {name}")
    actual_output = output / ("smoke" if args.smoke else "experiment")
    actual_output.mkdir(parents=True, exist_ok=True)
    log = actual_output / "progress.log"
    if (actual_output / "completed.json").exists():
        raise FileExistsError("Run already completed")
    runtime = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
               "ultralytics": ultralytics.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
               "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
               "host_log_timezone": time.tzname, "client_timezone": "Asia/Shanghai",
               "protocol_sha256": sha(protocol_path), "started_utc": datetime.now(timezone.utc).isoformat(),
               "sources": {str(path.relative_to(STAGE)): sha(path) for path in
                    (Path(__file__), STAGE / "src/gate0.py", STAGE / "src/strong_calibration.py")}}
    atomic_json(actual_output / "runtime.json", runtime)
    atomic_json(actual_output / "status.json", {"stage": "loading", "complete": False})
    paths = [data_root / name for name in protocol["selection"]]
    if args.smoke:
        paths = paths[:3]
    clean_model = gate0.load_fused_model(Path(protocol["model"]), device)
    conv_rows = gate0.list_conv_modules(clean_model)
    if len(conv_rows) != 88 or len(clean_model.names) != 10:
        raise ValueError("Unexpected historical model architecture")
    half_model = deepcopy(clean_model).half()
    items, gt_annotations, target_ids = [], [], []
    for image_index, path in enumerate(paths):
        tensor, bgr, ratio, left, top = gate0.image_tensor(path, protocol["imgsz"], device)
        truths = gate0.read_ground_truths(path, data_root, "val", bgr)
        items.append({"path": path, "truths": truths, "height": bgr.shape[0], "width": bgr.shape[1],
                      "target_start": len(target_ids)})
        for truth in truths:
            x1, y1, x2, y2 = truth.box
            gt_annotations.append({"id": len(gt_annotations) + 1, "image_id": image_index + 1,
                "category_id": truth.class_id, "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            target_ids.append(truth.target_id)
    ground_truth = {"info": {"description": "Frozen repeated RUOD-R Selection development set"},
        "images": [{"id": index + 1, "file_name": item["path"].name, "height": item["height"], "width": item["width"]}
                   for index, item in enumerate(items)], "annotations": gt_annotations,
        "categories": [{"id": int(key), "name": str(value)} for key, value in clean_model.names.items()]}
    atomic_json(actual_output / "ground_truth.json", ground_truth)
    atomic_json(actual_output / "target_ids.json", target_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = ground_truth
        coco.createIndex()
    for model, dtype in ((clean_model, torch.float32), (half_model, torch.float16)):
        with torch.inference_mode():
            for _ in range(3):
                model(tensor.to(dtype=dtype))
    torch.cuda.synchronize()
    evaluator_model = None
    wrappers = None
    results = {}

    def evaluate_group(label, arms, ranges=None):
        nonlocal evaluator_model, wrappers
        destinations = {arm: actual_output / label / arm for arm in arms}
        if all((dest / "metrics.json").exists() for dest in destinations.values()):
            return {arm: json.loads((dest / "metrics.json").read_text(encoding="utf-8")) for arm, dest in destinations.items()}
        detection_rows = {arm: [] for arm in arms}
        boxes = {arm: [] for arm in arms}
        offsets = {arm: [0] for arm in arms}
        hit_masks = {arm: [] for arm in arms}
        image_counts = {arm: [] for arm in arms}
        forward_seconds = {arm: 0.0 for arm in arms}
        for dest in destinations.values():
            dest.mkdir(parents=True, exist_ok=True)
        if ranges is not None:
            calibration.configure(wrappers, "Q", ranges)
        started = time.perf_counter()
        with torch.inference_mode():
            for image_index, item in enumerate(items):
                tensor, _bgr, ratio, left, top = gate0.image_tensor(item["path"], protocol["imgsz"], device)
                for arm in arms:
                    if arm == "FP16":
                        model_input, current_model = tensor.half(), half_model
                    elif arm == "FP32":
                        model_input, current_model = tensor, clean_model
                    else:
                        calibration.configure(wrappers, arm)
                        model_input, current_model = tensor, evaluator_model
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    raw = current_model(model_input)
                    prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
                    if prediction.shape != (1, 14, 8400) or not torch.isfinite(prediction).all():
                        raise ValueError(f"Unexpected or nonfinite output for {arm}")
                    torch.cuda.synchronize()
                    forward_seconds[arm] += time.perf_counter() - tick
                    detections = gate0.decode_detections(prediction.float(), ratio, left, top,
                        item["width"], item["height"], protocol)
                    target_matches = gate0.match_targets(item["truths"], detections, protocol["primary_conf"], protocol["match_iou"])
                    hits = [row["matched"] for row in target_matches]
                    hit_masks[arm].extend(hits)
                    confident = sum(det.confidence >= protocol["primary_conf"] for det in detections)
                    image_counts[arm].append([sum(hits), confident - sum(hits)])
                    rows = []
                    for det in detections:
                        x1, y1, x2, y2 = det.box
                        rows.append([x1, y1, x2, y2, det.confidence, det.class_id])
                        detection_rows[arm].append({"image_id": image_index + 1, "category_id": det.class_id,
                            "bbox": [x1, y1, max(0, x2 - x1), max(0, y2 - y1)], "score": det.confidence})
                    boxes[arm].extend(rows)
                    offsets[arm].append(len(boxes[arm]))
                if (image_index + 1) % 50 == 0 or image_index + 1 == len(items):
                    gate0.append_log(log, f"{label} images={image_index + 1}/{len(items)} arms={len(arms)} elapsed={time.perf_counter()-started:.1f}s")
                    atomic_json(actual_output / "status.json", {"stage": label, "images": image_index + 1,
                        "total_images": len(items), "arms": arms, "complete": False})
        scored = {}
        for arm, destination in destinations.items():
            np.savez_compressed(destination / "detections.npz", boxes=np.asarray(boxes[arm], dtype=np.float64).reshape(-1, 6),
                                offsets=np.asarray(offsets[arm], dtype=np.int64))
            np.savez_compressed(destination / "targets.npz", matched=np.asarray(hit_masks[arm], dtype=bool),
                                image_counts=np.asarray(image_counts[arm], dtype=np.int32))
            metrics = coco_score(coco, detection_rows[arm], destination)
            metrics.update({"TP_025": int(sum(row[0] for row in image_counts[arm])),
                            "FP_025": int(sum(row[1] for row in image_counts[arm])),
                            "images": len(items), "targets": len(target_ids),
                            "forward_seconds": forward_seconds[arm],
                            "group_wall_seconds": time.perf_counter() - started,
                            "arm": arm, "label": label})
            atomic_json(destination / "metrics.json", metrics)
            scored[arm] = metrics
            gate0.append_log(log, f"{label}/{arm} AP={metrics['AP']:.5f} AP_small={metrics['AP_small']} TP={metrics['TP_025']} FP={metrics['FP_025']}")
        return scored

    results["references"] = evaluate_group("references", ["FP32", "FP16"])
    chosen = None
    draws = protocol["calibration_draws"][:1] if args.smoke else protocol["calibration_draws"]
    for draw_index, draw in enumerate(draws):
        calibration_paths = [data_root / name for name in draw["images"]]
        if args.smoke:
            calibration_paths = calibration_paths[:4]
        destination = actual_output / f"draw{draw_index}/calibration"
        range_file = destination / "ranges.json"
        if range_file.exists():
            methods = json.loads(range_file.read_text(encoding="utf-8"))["ranges"]
        else:
            methods = calibration.calibrate_ranges(clean_model, calibration_paths, protocol["imgsz"], device, log, destination)
        if evaluator_model is None:
            evaluator_model = deepcopy(clean_model)
            wrappers = calibration.install(evaluator_model, methods["maxabs"])
            evaluator_model.to(device)
        selected_methods = protocol["calibration_methods"] if draw_index == 0 else [chosen]
        for method in selected_methods:
            label = f"draw{draw_index}/{method}"
            results[label] = evaluate_group(label, protocol["arms"], methods[method])
            atomic_json(actual_output / "results.json", results)
        if draw_index == 0:
            chosen = max(protocol["calibration_methods"], key=lambda method: results[f"draw0/{method}"]["Q"]["AP"])
            atomic_json(actual_output / "method_selection.json", {"method": chosen,
                "rule": protocol["method_selection"], "development_only": True,
                "Q_AP": {method: results[f"draw0/{method}"]["Q"]["AP"] for method in protocol["calibration_methods"]}})
            gate0.append_log(log, f"development calibration selection={chosen}")
    atomic_json(actual_output / "completed.json", {"complete": True, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "selected_method": chosen, "draws": len(draws), "protocol_sha256": sha(protocol_path), "smoke": args.smoke})
    atomic_json(actual_output / "status.json", {"stage": "completed", "complete": True})
    print("COMPLETED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
