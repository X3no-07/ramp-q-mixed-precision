"""Run the frozen YOLOv8n RUOD-R quantization comparisons on the local GPU."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import numpy as np
import torch
import torchvision
import ultralytics
import yaml

from run_strong_calibration_development import STAGE, atomic_json, sha
import gate0
import strong_calibration as calibration


ROOT = STAGE / "artifacts/yolov8_ruod_20261201"
OUTPUT = Path(os.environ.get("RAMPQ_RUOD_OUTPUT", "artifacts/ruod_followup")).resolve()
PLAN_HASH = "f2cc257ebea84037093c67997242207a2a31a6017e3a10ab3a55091d38c05acf"
PAIR = "pair_FP16"
EARLY = "early_blocks_0_2_FP16"
BLOCK_SIZE = 50


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def architecture(model):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prefix, block, _ = name.split(".", 2)
            if prefix != "model":
                raise ValueError(name)
            rows.append((name, module, "early" if int(block) <= 2 else "other"))
    return rows


def checked_inputs():
    plan_path = ROOT / "evaluation_plan.json"
    plan = read(plan_path)
    settings = read(ROOT / "training_settings.json")
    marker = read(ROOT / "training_completed.json")
    model = Path(marker["best"])
    for path, expected in ((model, marker["sha256"]), (plan_path, PLAN_HASH),
                           (ROOT / "manifest.json", settings["manifest_sha256"]),
                           (ROOT / "dataset.yaml", settings["dataset_sha256"])):
        if sha(path) != expected:
            raise ValueError(f"File identity mismatch: {path}")
    if settings["ultralytics"] != ultralytics.__version__:
        raise ValueError("Training and evaluation Ultralytics versions differ")
    manifest = read(ROOT / "manifest.json")
    hashes = {}
    config = yaml.safe_load((ROOT / "dataset.yaml").read_text(encoding="utf-8"))
    for split, filename in (("train", config["train"]), ("development", config["val"]),
                            ("holdout", ROOT / "holdout.txt")):
        rows = manifest[split]
        if [row["path"] for row in rows] != Path(filename).read_text(encoding="utf-8").splitlines():
            raise ValueError(f"Image membership mismatch: {split}")
        hashes[split] = {row["sha256"] for row in rows}
    if (len(hashes["development"]) != 350 or len(hashes["holdout"]) != 350
            or hashes["development"] & hashes["holdout"]
            or hashes["train"] & (hashes["development"] | hashes["holdout"])):
        raise ValueError("Overlapping or incomplete evaluation sets")
    train = {row["path"]: row["sha256"] for row in manifest["train"]}
    if len(plan["calibration_images"]) != 5:
        raise ValueError("Unexpected number of calibration draws")
    for paths in plan["calibration_images"]:
        if len(paths) != 64 or len({train[name] for name in paths}) != 64:
            raise ValueError("Calibration draw differs from 64 distinct training images")
    return plan, manifest, model, settings, train


def validate_split(rows, data_root):
    for row in rows:
        path = Path(row["path"])
        label = gate0.label_path_for(path, data_root, "val")
        if sha(path) != row["sha256"] or sha(label) != row["label_sha256"]:
            raise ValueError(f"Changed evaluation image or label: {path}")


def calibration_ranges(model, rows, paths, known_hashes, log, folder, method):
    cache = folder / "ranges.json"
    if cache.exists():
        payload = read(cache)
        if set(payload["observations"]) != {name for name, _, _ in rows} or set(payload["observations"].values()) != {len(paths)}:
            raise ValueError(f"Incomplete calibration at {folder}")
        return payload["ranges"][method]
    for path in paths:
        if sha(path) != known_hashes[str(path)]:
            raise ValueError(f"Changed calibration image: {path}")
    return calibration.calibrate_ranges(model, paths, 640, torch.device("cuda:0"), log, folder, rows)[method]


def save_block(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, offsets=np.cumsum([0] + [len(array) for array in arrays]),
                            xyxy_score_class=np.concatenate(arrays))
    tmp.replace(path)


def set_precision(wrappers, names):
    for wrapper in wrappers:
        wrapper.restore_fp16 = wrapper.name in names
        wrapper.enabled = not wrapper.restore_fp16


@torch.inference_mode()
def predict_split(clean, model, wrappers, arms, images, folders, config, log, draw):
    for start in range(0, len(images), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, len(images))
        block = f"images_{start:04d}_{stop:04d}.npz"
        active = {name: folders[name] / block for name in folders if not (folders[name] / block).exists()}
        if not active:
            continue
        arrays = {name: [] for name in active}
        for path in images[start:stop]:
            tensor, bgr, ratio, left, top = gate0.image_tensor(path, 640, torch.device("cuda:0"))
            for name in active:
                if name == "FP32":
                    raw = clean(tensor)
                else:
                    set_precision(wrappers, arms[name])
                    raw = model(tensor)
                pred = raw[0] if isinstance(raw, (tuple, list)) else raw
                if pred.shape != (1, 14, 8400) or not torch.isfinite(pred).all():
                    raise ValueError(f"Bad output: {name}, {path}")
                found = gate0.decode_detections(pred.float(), ratio, left, top, bgr.shape[1], bgr.shape[0], config)
                arrays[name].append(np.asarray([(*d.box, d.confidence, d.class_id) for d in found],
                                               dtype=np.float64).reshape(-1, 6))
        for name, destination in active.items():
            save_block(destination, arrays[name])
        gate0.append_log(log, f"draw={draw + 1} images={stop}/{len(images)} configurations={','.join(active)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "holdout"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.split != "development":
        parser.error("Use development images for the smoke check")
    plan, manifest, weights, settings, train = checked_inputs()
    out = OUTPUT / ("smoke" if args.smoke else "evaluation")
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{args.split}.log"
    if args.split == "holdout":
        lock = read(out / "development_thresholds.json")
        if lock["contract_sha256"] != sha(out / "contract.json"):
            raise ValueError("Development thresholds differ from inference contract")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20260906)
    clean = gate0.load_fused_model(weights, torch.device("cuda:0"))
    rows = architecture(clean)
    early = [name for name, _, group in rows if group == "early"]
    if len(rows) != 64 or len(early) != 6 or early[0] != "model.0.conv" or early[-1] != "model.2.m.0.cv2.conv":
        raise ValueError(f"Unexpected convolution architecture: {early}")
    arms = {"FP32": [], "Q": [], "stem_FP16": [early[0]], EARLY: early, PAIR: [early[0], early[-1]]}
    if set(plan["comparisons"]) != set(arms) - {PAIR}:
        raise ValueError("Experimental arms differ from plan")
    contract = {"plan_sha256": PLAN_HASH, "manifest_sha256": settings["manifest_sha256"], "best_sha256": sha(weights),
                "smoke": args.smoke, "arms": arms, "float_reference": "clean fused model",
                "supplemental_comparison": "pair_FP16 versus early_blocks_0_2_FP16 chosen before holdout inference to match YOLO11n layer restoration.",
                "calibration": plan["calibration_method"], "quantized_convolutions": [name for name, _, _ in rows],
                "primary_comparison": ["Q", EARLY], "mid_budget": 4, "budgets": plan["fp_budget_per_image"],
                "thresholds": "Lowest development confidence threshold meeting each budget without splitting score ties. Transfer unchanged to holdout. Also report common confidence 0.25.",
                "miss_classification": "For a discordant target, test retained post-NMS candidates in the missing arm with the true class and IoU >= 0.5. No such candidate, best score below cutoff, or one-to-one assignment.",
                "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                "ultralytics": ultralytics.__version__, "device": torch.cuda.get_device_name(0), "nms": "torchvision, single image",
                "source_sha256": {p.name: sha(p) for p in (Path(__file__), Path(calibration.__file__), Path(gate0.__file__))}}
    contract_path = out / "contract.json"
    if contract_path.exists():
        if read(contract_path) != contract:
            raise ValueError("Existing run has a different contract")
    else:
        atomic_json(contract_path, contract)
    selection = manifest[args.split][:3] if args.smoke else manifest[args.split]
    validate_split(selection, Path(manifest["source"]))
    images = [Path(row["path"]) for row in selection]
    for draw, names in enumerate(plan["calibration_images"][:1] if args.smoke else plan["calibration_images"]):
        gate0.append_log(log, f"{args.split} draw={draw + 1} begin")
        paths = [Path(name) for name in (names[:3] if args.smoke else names)]
        ranges = calibration_ranges(clean, rows, paths, train, log, out / f"draw{draw}/calibration", plan["calibration_method"])
        model = deepcopy(clean)
        wrappers = calibration.install(model, ranges, architecture(model))
        model.cuda().eval()
        with torch.inference_mode():
            sample, *_ = gate0.image_tensor(paths[0], 640, torch.device("cuda:0"))
            ref, bypass = clean(sample)[0], model(sample)[0]
            if not torch.equal(ref, bypass):
                raise ValueError("Bypassed quantization changes raw model output")
        folders = {name: out / ("reference" if name == "FP32" else f"draw{draw}") / args.split / name for name in arms}
        predict_split(clean, model, wrappers, arms, images, folders, plan, log, draw)
        del model, wrappers
    atomic_json(out / f"{args.split}_inference_completed.json", {"images": len(images),
                "draws": 1 if args.smoke else 5, "contract_sha256": sha(contract_path)})
    gate0.append_log(log, f"{args.split} inference complete")


if __name__ == "__main__":
    main()
