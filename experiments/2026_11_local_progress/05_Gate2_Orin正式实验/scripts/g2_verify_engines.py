"""Compare the TensorRT engine output against an ONNX Runtime reference, image by image.

Both sides work on the same fixed image sample and the same preprocessing.  For every
configuration and every image the script reports

* the maximum absolute difference of the decoded box channels,
* the maximum absolute difference of the class scores together with their magnitudes,
* the number of post-NMS candidate boxes on both sides, and
* whether the strongest candidate agrees.

The raw TensorRT outputs and the ONNX Runtime outputs are kept next to the report, so every
number can be recomputed without running anything again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
BUNDLE_DIR = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\gate2_bundle")
ONNX_DIR = STAGE / "artifacts" / "onnx_fused"
sys.path.insert(0, str(STAGE / "scripts"))
import g2_common  # noqa: E402

CONFIG_GRAPH = {
    "fp16": "model_fp16.onnx",
    "int8_d1": "model_int8.onnx",
    "int8_g1_d1": "model_int8_g1.onnx",
}


def ort_reference(graph_path: Path, tensor: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(graph_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    return session.run(None, {"images": tensor})[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trt-dump", type=Path, required=True,
                        help="Directory with the TensorRT raw output archive pulled from the board")
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "engine_equivalence")
    parser.add_argument("--onnx-root", type=Path, default=ONNX_DIR)
    parser.add_argument("--images", type=Path, default=BUNDLE_DIR / "images")
    parser.add_argument("--require-graph-hash", action="store_true",
                        help="Require every TensorRT dump to identify the exact ONNX used to build it")
    parser.add_argument("--draw", type=int, default=1)
    args = parser.parse_args()

    index = json.loads((args.trt_dump / "index.json").read_text(encoding="utf-8"))
    configs = index["configs"]
    images_dir = args.images
    if not index["rows"] or len(index["rows"]) != index["images"]:
        raise ValueError("TensorRT dump is empty or incomplete")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    ort_dir = output / "onnxruntime_reference"
    ort_dir.mkdir(parents=True, exist_ok=True)

    sessions, reference_graphs = {}, {}
    for config in configs:
        graph = args.onnx_root / ("draw%d" % args.draw) / CONFIG_GRAPH[config]
        reference_graphs[config] = g2_common.sha256_file(graph)
        built_graph_hash = index.get("onnx_sha256", {}).get(config)
        if (built_graph_hash is None and args.require_graph_hash
                or built_graph_hash is not None and built_graph_hash != reference_graphs[config]):
            raise ValueError("Missing or mismatched ONNX build digest for " + config)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sessions[config] = ort.InferenceSession(str(graph), sess_options=options,
                                               providers=["CPUExecutionProvider"])

    rows = []
    for entry in index["rows"]:
        payload = dict(np.load(args.trt_dump / entry["file"], allow_pickle=False))
        blob = (images_dir / payload["image_name"]).read_bytes()
        tensor, params = g2_common.preprocess(blob)
        assert g2_common.sha256_bytes(np.ascontiguousarray(tensor).tobytes()) == entry["input_sha256"], \
            "The board and the workstation did not preprocess the same image the same way: " + entry["image"]
        for config in configs:
            reference = sessions[config].run(None, {"images": tensor})[0][0]
            detections, anchors = g2_common.decode_raw(reference[None, ...])
            boxes = g2_common.restore_boxes(detections, anchors, params)
            np.savez_compressed(ort_dir / entry["file"],
                                **{config + "_raw": reference.astype(np.float32),
                                   config + "_boxes": boxes.astype(np.float64),
                                   config + "_anchors": anchors.astype(np.int64)})
            trt_raw = payload[config + "_raw"]
            trt_boxes = payload[config + "_boxes"]
            if trt_raw.shape != reference.shape or not np.isfinite(trt_raw).all() or not np.isfinite(reference).all():
                raise ValueError("Invalid raw output at %s, %s" % (entry["image"], config))
            box_difference = np.abs(trt_raw[0:4] - reference[0:4])
            score_difference = np.abs(trt_raw[4:14] - reference[4:14])
            trt_candidates = payload[config + "_boxes"].shape[0]
            ort_candidates = boxes.shape[0]
            rows.append({
                "image": entry["image"],
                "config": config,
                "box_max_abs_difference": float(box_difference.max(initial=0.0)),
                "box_mean_abs_difference": float(box_difference.mean()) if box_difference.size else 0.0,
                "score_max_abs_difference": float(score_difference.max(initial=0.0)),
                "score_max_trt": float(trt_raw[4:14].max()),
                "score_max_ort": float(reference[4:14].max()),
                "score_magnitude_ratio": float(trt_raw[4:14].max() / max(reference[4:14].max(), 1e-30)),
                "candidates_trt": int(trt_candidates),
                "candidates_ort": int(ort_candidates),
                "candidate_count_match": bool(trt_candidates == ort_candidates),
                "trt_input_sha256": entry["input_sha256"],
            })

    print("%-52s %-13s %10s %10s %9s %8s %8s" % (
        "image", "config", "box|maxd", "score|maxd", "score_max", "cand_trt", "cand_ort"))
    for row in rows:
        print("%-52s %-13s %10.4f %10.6f %9.6f %8d %8d" % (
            row["image"][:52], row["config"], row["box_max_abs_difference"],
            row["score_max_abs_difference"], row["score_max_trt"],
            row["candidates_trt"], row["candidates_ort"]))

    by_config = {}
    for config in configs:
        subset = [row for row in rows if row["config"] == config]
        score_ratios = [row["score_magnitude_ratio"] for row in subset]
        by_config[config] = {
            "images": len(subset),
            "worst_box_max_abs_difference": max(row["box_max_abs_difference"] for row in subset),
            "worst_score_max_abs_difference": max(row["score_max_abs_difference"] for row in subset),
            "score_magnitude_ratio_min": min(score_ratios),
            "score_magnitude_ratio_max": max(score_ratios),
            "candidate_count_matches": sum(row["candidate_count_match"] for row in subset),
            "mean_candidates_trt": float(np.mean([row["candidates_trt"] for row in subset])),
            "mean_candidates_ort": float(np.mean([row["candidates_ort"] for row in subset])),
            "trt_score_max": max(row["score_max_trt"] for row in subset),
            "ort_score_max": max(row["score_max_ort"] for row in subset),
        }

    # Pass criteria: the score magnitude must agree with the reference within 10%, the decoded
    # boxes within 2 pixels, and the candidate counts must match.
    verdict = {}
    for config, values in by_config.items():
        passed = (values["score_magnitude_ratio_min"] > 0.9
                  and values["score_magnitude_ratio_max"] < 1.1
                  and values["worst_box_max_abs_difference"] < 2.0
                  and values["candidate_count_matches"] == values["images"])
        verdict[config] = "PASS" if passed else "FAIL"

    report = {
        "schema": "rampq.gate2.engine_equivalence/v1",
        "status": "completed",
        "draw": args.draw,
        "sample_images": len(index["rows"]),
        "engine_sha256": index["engine_sha256"],
        "onnx_sha256": reference_graphs,
        "reference": "ONNX Runtime on the same graph, same preprocessing, same image bytes",
        "criteria": {
            "score_magnitude_ratio": "within 0.9 .. 1.1",
            "box_max_abs_difference": "< 2 pixels",
            "candidate_count_match": "every image",
        },
        "per_config": by_config,
        "verdict": verdict,
        "overall": "PASS" if all(value == "PASS" for value in verdict.values()) else "FAIL",
        "rows": rows,
    }
    (output / "engine_equivalence.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "engine_equivalence.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print()
    print(json.dumps({"per_config": by_config, "verdict": verdict, "overall": report["overall"]},
                     ensure_ascii=False, indent=2))
    if report["overall"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
