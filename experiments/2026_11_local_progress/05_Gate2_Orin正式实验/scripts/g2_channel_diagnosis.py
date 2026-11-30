"""Per-channel diagnosis of the TensorRT versus ONNX Runtime difference.

The engine output and the reference output are compared channel by channel.  When the ratio
per channel is a constant that is not 1, the engine is applying a wrong scale to that channel;
when the ratio is scattered, the computation itself is wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
BUNDLE_DIR = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\gate2_bundle")
ONNX_DIR = STAGE / "artifacts" / "onnx_fused"
sys.path.insert(0, str(STAGE / "scripts"))
import g2_common  # noqa: E402

CONFIG_GRAPH = {
    "fp16": "model_fp16.onnx",
    "int8_d1": "model_int8.onnx",
    "int8_g1_d1": "model_int8_g1.onnx",
}


def main() -> None:
    base = STAGE / "artifacts" / "engine_equivalence"
    trt_files = sorted((base / "raw_trt").glob("*.npz"))
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sessions = {config: ort.InferenceSession(str(ONNX_DIR / "draw1" / graph), sess_options=options,
                                           providers=["CPUExecutionProvider"])
                for config, graph in CONFIG_GRAPH.items()}

    report = {}
    for config in CONFIG_GRAPH:
        channel_rows = []
        for trt_file in trt_files:
            payload = dict(np.load(trt_file, allow_pickle=False))
            blob = (BUNDLE_DIR / "images" / payload["image_name"]).read_bytes()
            tensor, _params = g2_common.preprocess(blob)
            reference = sessions[config].run(None, {"images": tensor})[0][0]
            actual = payload[config + "_raw"]
            for channel in range(14):
                mask = np.abs(reference[channel]) > 1e-3
                if not mask.any():
                    continue
                ratio = actual[channel][mask] / reference[channel][mask]
                median = float(np.median(ratio))
                channel_rows.append({
                    "channel": channel, "image": payload["image_id"],
                    "median_ratio": median,
                    "relative_spread": float(np.std(ratio) / abs(median)) if median else None,
                    "max_abs_difference": float(np.abs(actual[channel] - reference[channel]).max()),
                    "reference_absmax": float(np.abs(reference[channel]).max()),
                    "actual_absmax": float(np.abs(actual[channel]).max()),
                    "anchors_compared": int(mask.sum()),
                })
        summary = {}
        for channel in range(14):
            rows = [row for row in channel_rows if row["channel"] == channel]
            if not rows:
                continue
            summary["ch%02d" % channel] = {
                "median_ratio_min": min(row["median_ratio"] for row in rows),
                "median_ratio_max": max(row["median_ratio"] for row in rows),
                "max_abs_difference": max(row["max_abs_difference"] for row in rows),
                "reference_absmax": max(row["reference_absmax"] for row in rows),
                "actual_absmax": max(row["actual_absmax"] for row in rows),
                "relative_spread_max": max(row["relative_spread"] or 0 for row in rows),
            }
        report[config] = summary
        print("=" * 70)
        print(config)
        for name, values in summary.items():
            print("  %s  ratio %.6g .. %.6g   spread<=%.3g   |d|max=%9.4g  ref=%9.4g act=%9.4g" % (
                name, values["median_ratio_min"], values["median_ratio_max"],
                values["relative_spread_max"], values["max_abs_difference"],
                values["reference_absmax"], values["actual_absmax"]))

    out = base / "channel_diagnosis.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwritten", out)


if __name__ == "__main__":
    main()
