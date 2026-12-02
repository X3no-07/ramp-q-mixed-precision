"""Train the frozen RUOD-R YOLOv8n baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import torch
import ultralytics
from ultralytics import YOLO


STAGE = Path(os.environ.get("RAMPQ_GATE0_STAGE", Path(__file__).resolve().parents[1])).resolve()
ROOT = STAGE / "artifacts/yolov8_ruod_20261201"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    mode = "smoke_retry" if args.smoke else "training"
    config = ROOT / ("smoke.yaml" if args.smoke else "dataset.yaml")
    weights = ROOT / "yolov8n.pt"
    settings = {"weights_sha256": digest(weights), "dataset_sha256": digest(config),
                "manifest_sha256": digest(ROOT / "manifest.json"), "ultralytics": ultralytics.__version__,
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                "epochs": 1 if args.smoke else 30, "batch": 2 if args.smoke else 8,
                "image_size": 640, "seed": 20260906, "workers": 2}
    (ROOT / f"{mode}_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    model = YOLO(str(weights))
    model.train(data=str(config), epochs=settings["epochs"], batch=settings["batch"], imgsz=640,
                device=0, workers=2, seed=20260906, deterministic=True, patience=10,
                project=str(ROOT), name=mode, exist_ok=False, save=True, save_period=1, plots=False)
    path = ROOT / mode / "weights/best.pt"
    if not path.is_file():
        raise FileNotFoundError("Training returned without best.pt")
    (ROOT / f"{mode}_completed.json").write_text(
        json.dumps({"best": str(path), "sha256": digest(path)}), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    main()
