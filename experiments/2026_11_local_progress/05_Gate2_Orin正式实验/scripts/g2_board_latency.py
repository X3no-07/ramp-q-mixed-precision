"""Measure batch-1 engine latency and end-to-end latency on the Orin NX.

Every configuration is measured with the same board, the same power mode, the same input
size, the same workload, the same warm-up, the same timing boundaries and the same
synchronisation method.  Three separate metrics are reported:

``engine_latency_ms``
    CUDA-event timing around the TensorRT execution only.  The input tensor is already
    resident on the device, so this is the pure engine cost.
``preprocess_latency_ms``
    Wall-clock cost of JPEG decode plus letterbox on the host.
``pipeline_latency_ms``
    Wall-clock cost of the complete path: JPEG bytes in, detections out.  It includes
    preprocessing, the host-to-device copy, the execution, the device-to-host copy and the
    NMS plus box restoration.

Raw samples are written next to the summary so every percentile can be recomputed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_common  # noqa: E402
import g2_board_engine  # noqa: E402


def percentiles(samples):
    values = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean": float(values.mean()) if values.size else None,
        "stdev": float(values.std(ddof=1)) if values.size > 1 else None,
        "min": float(values.min()) if values.size else None,
        "p50": float(np.percentile(values, 50)) if values.size else None,
        "p90": float(np.percentile(values, 90)) if values.size else None,
        "p95": float(np.percentile(values, 95)) if values.size else None,
        "p99": float(np.percentile(values, 99)) if values.size else None,
        "max": float(values.max()) if values.size else None,
    }


def power_probe() -> dict:
    """Report whether the board exposes usable power instrumentation."""
    result = {"tegrastats": shutil_which("tegrastats")}
    try:
        output = subprocess.run(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, universal_newlines=True, timeout=4)
        result["sample"] = output.stdout.strip().splitlines()[-1] if output.stdout.strip() else ""
        result["reports_power_field"] = "POM_5V_IN" in result["sample"] or "VDD_IN" in result["sample"]
    except Exception as error:
        result["sample"] = ""
        result["reports_power_field"] = False
        result["error"] = type(error).__name__ + ": " + str(error)
    result["supported"] = bool(result.get("reports_power_field"))
    return result


def shutil_which(name: str):
    import shutil

    return shutil.which(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--images", type=int, default=50)
    args = parser.parse_args()

    import torch

    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for line in args.list.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    rows = rows[: args.images]

    blobs = [Path(row["path"]).read_bytes() for row in rows]
    tensors = []
    preprocess_samples = []
    for blob in blobs:
        started = time.perf_counter()
        tensor, _params = g2_common.preprocess(blob)
        preprocess_samples.append((time.perf_counter() - started) * 1000.0)
        tensors.append(tensor)

    engines = g2_board_engine.load_engines(args.engine_root, args.configs)
    events = {}
    for config, engine in engines.items():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        events[config] = (start, end)

    samples = {config: {"engine_latency_ms": [], "pipeline_latency_ms": []} for config in args.configs}
    detection_counts = {config: [] for config in args.configs}

    # Warm-up: identical for every configuration, not measured.
    for config, engine in engines.items():
        for index in range(args.warmup):
            engine.infer(tensors[index % len(tensors)])

    for repeat in range(args.repeats):
        for index, tensor in enumerate(tensors):
            for config, engine in engines.items():
                # --- engine-only latency (device input already resident) ---
                start, end = events[config]
                start.record()
                engine._set_input(tensor)
                engine._run()
                end.record()
                torch.cuda.synchronize()
                samples[config]["engine_latency_ms"].append(start.elapsed_time(end))

                # --- full pipeline latency (host bytes in, detections out) ---
                wall_started = time.perf_counter()
                pipeline_tensor, params = g2_common.preprocess(blobs[index])
                raw = engine.infer(pipeline_tensor)
                detections, anchors = g2_common.decode_raw(raw)
                g2_common.restore_boxes(detections, anchors, params)
                samples[config]["pipeline_latency_ms"].append((time.perf_counter() - wall_started) * 1000.0)
                detection_counts[config].append(int(detections.shape[0]))
        print("repeat %d/%d done" % (repeat + 1, args.repeats), flush=True)

    power = power_probe()
    report = {
        "schema": "rampq.gate2.latency/v1",
        "status": "completed",
        "board": {
            "machine": os.uname().machine,
            "jetson_linux": Path("/etc/nv_tegra_release").read_text().strip(),
            "power_mode": subprocess.run(["/usr/sbin/nvpmodel", "-q"], stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, universal_newlines=True,
                                         timeout=20).stdout.strip(),
            "fan_service": subprocess.run(["systemctl", "is-active", "nvfancontrol.service"],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          universal_newlines=True, timeout=20).stdout.strip(),
        },
        "protocol": {
            "batch_size": 1, "imgsz": 640, "images": len(tensors), "warmup": args.warmup,
            "repeats": args.repeats, "samples_per_config": len(tensors) * args.repeats,
            "synchronisation": "torch.cuda.synchronize after every timed execution",
            "engine_timing": "CUDA events around the TensorRT execution only",
            "pipeline_timing": "wall clock from JPEG bytes to restored detections",
            "same_workload_for_every_configuration": True,
        },
        "power_instrumentation": power,
        "energy_measured": bool(power.get("supported")),
        "preprocess_latency_ms": percentiles(preprocess_samples),
        "per_config": {},
        "raw_samples": {config: samples[config] for config in samples},
        "detection_counts": {config: {"min": min(detection_counts[config]),
                                      "max": max(detection_counts[config]),
                                      "mean": statistics.fmean(detection_counts[config])}
                             for config in detection_counts},
    }
    for config in args.configs:
        report["per_config"][config] = {
            "engine_latency_ms": percentiles(samples[config]["engine_latency_ms"]),
            "pipeline_latency_ms": percentiles(samples[config]["pipeline_latency_ms"]),
            "engine_sha256": g2_common.sha256_file(Path(args.engine_root) / config / "model.engine"),
            "execution_api": engines[config].execution_api,
        }
    g2_common.write_json(output / "latency.json", report)
    g2_common.write_json(output / "latency_raw_samples.json", report["raw_samples"])
    print(json.dumps({"per_config": {c: {"engine_p50": v["engine_latency_ms"]["p50"],
                                         "engine_p95": v["engine_latency_ms"]["p95"],
                                         "pipeline_p50": v["pipeline_latency_ms"]["p50"],
                                         "pipeline_p95": v["pipeline_latency_ms"]["p95"]}
                                 for c, v in report["per_config"].items()},
                       "energy_measured": report["energy_measured"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
