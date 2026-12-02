"""Compare first-convolution FP16 recovery with first-plus-one G1 recovery."""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import time

SNAPSHOT = Path(__file__).resolve().parents[1]
STAGE = Path(os.environ.get("RAMPQ_GATE0_STAGE", SNAPSHOT)).resolve()
PREVIOUS = STAGE / "artifacts/20261103_strong_calibration_development"
sys.path.insert(0, str(SNAPSHOT / "src"))
sys.path.insert(0, str(PREVIOUS / "runtime"))
from run_strong_calibration_development import atomic_json, coco_score, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["YOLO_CONFIG_DIR"] = str(out / "runtime_settings")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import numpy as np
    import torch
    import ultralytics
    from pycocotools.coco import COCO
    import gate0
    import strong_calibration as calibration

    if ultralytics.__version__ != "8.4.142" or not torch.cuda.is_available():
        raise RuntimeError("Requires Ultralytics 8.4.142 and a CUDA GPU")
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
    protocol_path = PREVIOUS / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data_root = Path(protocol["dataset_root"])
    if sha(protocol["model"]) != protocol["model_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    for name, identity in protocol["inputs"].items():
        if sha(data_root / name) != identity["sha256"]:
            raise ValueError(f"Input hash mismatch: {name}")
    device = torch.device("cuda:0")
    clean = gate0.load_fused_model(Path(protocol["model"]), device)
    rows = gate0.list_conv_modules(clean)
    group_names = [name for name, _, group in rows if group == "G1"]
    if len(rows) != 88 or len(group_names) != 6 or group_names[0] != "model.0.conv":
        raise ValueError(f"Unexpected architecture: {group_names}")
    paths = [data_root / name for name in protocol["selection"]]
    if args.smoke:
        paths = paths[:3]
    items, target_ids, annotations = [], [], []
    for index, path in enumerate(paths):
        _, bgr, _, _, _ = gate0.image_tensor(path, protocol["imgsz"], device)
        truths = gate0.read_ground_truths(path, data_root, "val", bgr)
        items.append((path, truths, bgr.shape[0], bgr.shape[1]))
        for truth in truths:
            x1, y1, x2, y2 = truth.box
            annotations.append({"id": len(annotations)+1, "image_id": index+1, "category_id": truth.class_id,
                "bbox": [x1,y1,x2-x1,y2-y1], "area": (x2-x1)*(y2-y1), "iscrowd": 0})
            target_ids.append(truth.target_id)
    if not args.smoke:
        old_ids = json.loads((PREVIOUS / "experiment/target_ids.json").read_text(encoding="utf-8"))
        if target_ids != old_ids:
            raise ValueError("Target ordering differs from original development run")
    ground_truth = {"info": {}, "images": [{"id": i+1, "file_name": p.name, "height": h, "width": w}
                    for i, (p, _, h, w) in enumerate(items)], "annotations": annotations,
                    "categories": [{"id": int(k), "name": str(v)} for k,v in clean.names.items()]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = ground_truth
        coco.createIndex()
    arms = {"FP32": (), "Q": (), "stem": (group_names[0],), "G1": tuple(group_names)}
    arms.update({f"pair_{i}": (group_names[0], name) for i,name in enumerate(group_names[1:], 1)})
    atomic_json(out / "contract.json", {"scope": "exploratory, reused 350-image development set, simulated QDQ",
        "method": "percentile_99.99", "arms": arms, "smoke": args.smoke,
        "protocol_sha256": sha(protocol_path), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "ultralytics": ultralytics.__version__})
    atomic_json(out / "target_ids.json", target_ids)
    model = deepcopy(clean)
    initial_ranges = json.loads((PREVIOUS / "experiment/draw0/calibration/ranges.json").read_text(encoding="utf-8"))["ranges"]["percentile_99.99"]
    wrappers = calibration.install(model, initial_ranges)
    model.to(device)
    draws = range(1 if args.smoke else 5)
    for draw in draws:
        ranges = json.loads((PREVIOUS / f"experiment/draw{draw}/calibration/ranges.json").read_text(encoding="utf-8"))["ranges"]["percentile_99.99"]
        calibration.configure(wrappers, "Q", ranges)
        masks = {name: [] for name in arms}
        image_counts = {name: [] for name in arms}
        detections = {name: [] for name in arms}
        started = time.perf_counter()
        with torch.inference_mode():
            for image_index, (path, truths, height, width) in enumerate(items):
                tensor, _, ratio, left, top = gate0.image_tensor(path, protocol["imgsz"], device)
                for name, restored in arms.items():
                    for wrapper in wrappers:
                        wrapper.enabled = wrapper.name not in restored
                        wrapper.restore_fp16 = wrapper.name in restored
                        wrapper.keep_input_float = False
                    raw = clean(tensor) if name == "FP32" else model(tensor)
                    pred = raw[0] if isinstance(raw, (tuple,list)) else raw
                    if pred.shape != (1,14,8400) or not torch.isfinite(pred).all():
                        raise ValueError(f"Invalid prediction: {name}")
                    found = gate0.decode_detections(pred.float(), ratio, left, top, width, height, protocol)
                    matches = gate0.match_targets(truths, found, protocol["primary_conf"], protocol["match_iou"])
                    hits = [m["matched"] for m in matches]
                    masks[name].extend(hits)
                    image_counts[name].append([sum(hits), sum(x.confidence >= protocol["primary_conf"] for x in found)-sum(hits)])
                    for det in found:
                        x1,y1,x2,y2 = det.box
                        detections[name].append({"image_id": image_index+1, "category_id": det.class_id,
                            "bbox": [x1,y1,max(0,x2-x1),max(0,y2-y1)], "score": det.confidence})
                if (image_index+1) % 25 == 0 or image_index+1 == len(items):
                    print(f"draw={draw} images={image_index+1}/{len(items)} seconds={time.perf_counter()-started:.1f}", flush=True)
        draw_out = out / f"draw{draw}"
        draw_out.mkdir()
        metrics = {}
        for name in arms:
            dest = draw_out / name
            dest.mkdir()
            np.savez_compressed(dest / "targets.npz", matched=np.asarray(masks[name], dtype=bool), image_counts=np.asarray(image_counts[name], dtype=np.int32))
            metrics[name] = coco_score(coco, detections[name], dest)
            metrics[name].update({"TP_025": int(sum(x[0] for x in image_counts[name])), "FP_025": int(sum(x[1] for x in image_counts[name]))})
            atomic_json(dest / "detections.json", detections[name])
        atomic_json(draw_out / "metrics.json", metrics)
        ref = np.asarray(masks["FP32"], dtype=bool)
        q = np.asarray(masks["Q"], dtype=bool)
        stem = np.asarray(masks["stem"], dtype=bool)
        results = {}
        for name in arms:
            if name in ("FP32", "Q"):
                continue
            candidate = np.asarray(masks[name], dtype=bool)
            gained = ref & ~q & candidate
            lost = ref & q & ~candidate
            results[name] = {"recovered_fp32_subset": int(gained.sum()), "lost_fp32_subset": int(lost.sum()),
                "net_fp32_subset": int(gained.sum()-lost.sum()), "total_hit_change": int(candidate.sum()-q.sum()),
                "gain_vs_stem": int((candidate & ~stem).sum()), "loss_vs_stem": int((stem & ~candidate).sum()),
                "gained_ids_vs_stem": [target_ids[i] for i in np.flatnonzero(candidate & ~stem)],
                "lost_ids_vs_stem": [target_ids[i] for i in np.flatnonzero(stem & ~candidate)]}
        for name, old_name in (("FP32", "references/FP32"), ("Q", f"draw{draw}/percentile_99.99/Q"),
                                ("stem", f"draw{draw}/percentile_99.99/R_stem_FP16"),
                                ("G1", f"draw{draw}/percentile_99.99/R_G1_FP16")):
            with np.load(PREVIOUS / "experiment" / old_name / "targets.npz") as archive:
                previous_hits = archive["matched"][:len(target_ids)]
                previous_counts = archive["image_counts"][:len(items)]
                results.setdefault("previous_replay", {})[name] = {
                    "changed_target_hits": int(np.count_nonzero(np.asarray(masks[name]) != previous_hits)),
                    "changed_image_count_cells": int(np.count_nonzero(np.asarray(image_counts[name]) != previous_counts))}
        atomic_json(draw_out / "comparison.json", results)
        print(f"draw={draw} saved", flush=True)
    combined = {name: [] for name in arms if name not in ("FP32", "Q")}
    for draw in draws:
        comp = json.loads((out / f"draw{draw}/comparison.json").read_text(encoding="utf-8"))
        metrics = json.loads((out / f"draw{draw}/metrics.json").read_text(encoding="utf-8"))
        for name in combined:
            combined[name].append({"draw": draw, **{key: value for key,value in comp[name].items() if not key.endswith("_ids_vs_stem")},
                                   "AP": metrics[name]["AP"], "AP_small": metrics[name]["AP_small"],
                                   "TP_025": metrics[name]["TP_025"], "FP_025": metrics[name]["FP_025"],
                                   "Q_AP": metrics["Q"]["AP"], "Q_FP_025": metrics["Q"]["FP_025"]})
    summary = {}
    for name, entries in combined.items():
        numeric = [key for key,value in entries[0].items() if key != "draw" and isinstance(value, (int,float))]
        summary[name] = {"draws": entries, "mean": {key: float(np.mean([item[key] for item in entries])) for key in numeric}}
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "completed.json", {"complete": True, "draws": len(draws), "smoke": args.smoke})


if __name__ == "__main__":
    main()
