"""Dump the raw TensorRT output and the post-NMS candidates for a fixed image sample.

Run on the board.  For every configuration and every image the raw ``(1, 14, 8400)`` detector
output and the post-NMS candidate rows are written to one compressed archive, so the same
sample can be compared against an ONNX Runtime reference produced on the workstation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_common  # noqa: E402
import g2_board_engine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-root", type=Path, default=Path("/home/nvidia/rampq/gate2/engines"))
    parser.add_argument("--list", type=Path, default=Path("/home/nvidia/rampq/gate2/image_list.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("/home/nvidia/rampq/gate2/raw_trt"))
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.list.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    engines = {}
    engine_hashes, graph_hashes = {}, {}
    for config in args.configs:
        directory = args.engine_root / config
        engine = directory / "model.engine"
        engine_hashes[config] = g2_common.sha256_file(engine)
        graph = directory / "model.onnx"
        receipt = directory / "build_result.json"
        if graph.is_file() and receipt.is_file():
            build = g2_common.read_json(receipt)
            graph_hash = g2_common.sha256_file(graph)
            if (build.get("status") != "BUILT_AND_DESERIALIZED"
                    or build.get("onnx_sha256") != graph_hash
                    or build.get("engine_sha256") != engine_hashes[config]):
                raise ValueError("Engine, graph and build receipt disagree: " + config)
            graph_hashes[config] = graph_hash
        engines[config] = g2_board_engine.LoadedEngine(engine, config)
    print("loaded engines:", {c: e.execution_api for c, e in engines.items()}, flush=True)

    summary = []
    for index, row in enumerate(rows):
        blob = Path(row["path"]).read_bytes()
        if g2_common.sha256_bytes(blob) != row["sha256"]:
            raise ValueError("Image does not match the sample list: " + row["image_id"])
        tensor, params = g2_common.preprocess(blob)
        payload = {"image_id": row["image_id"], "image_sha256": row["sha256"],
                   "image_name": Path(row["path"]).name,
                   "input_sha256": hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()}
        for config, engine in engines.items():
            raw = engine.infer(tensor)
            detections, anchors = g2_common.decode_raw(raw)
            boxes = g2_common.restore_boxes(detections, anchors, params)
            payload[config + "_raw"] = raw[0].astype(np.float32)
            payload[config + "_boxes"] = boxes.astype(np.float64)
            payload[config + "_anchors"] = anchors.astype(np.int64)
            scores = raw[0, 4:14]
            payload[config + "_score_max"] = np.asarray([scores.max()], dtype=np.float64)
            payload[config + "_box_min"] = np.asarray([raw[0, 0:4].min(), raw[0, 0:4].max()], dtype=np.float64)
        path = args.out / ("%03d_%s.npz" % (index, row["image_id"].replace("/", "_")))
        np.savez_compressed(path, **payload)
        summary.append({"image": row["image_id"], "file": path.name,
                        "input_sha256": payload["input_sha256"],
                        "per_config": {c: {"score_max": float(payload[c + "_score_max"][0]),
                                           "candidates": int(payload[c + "_boxes"].shape[0])}
                                       for c in args.configs}})
        print("%2d/%d %-46s " % (index + 1, len(rows), row["image_id"]) +
              "  ".join("%s score_max=%.6g cand=%d" % (c, payload[c + "_score_max"][0],
                                                      payload[c + "_boxes"].shape[0]) for c in args.configs),
              flush=True)

    (args.out / "index.json").write_text(json.dumps({
        "schema": "rampq.gate2.raw_trt_dump/v1",
        "images": len(rows),
        "configs": args.configs,
        "engine_sha256": engine_hashes,
        "onnx_sha256": graph_hashes,
        "rows": summary,
    }, indent=2), encoding="utf-8")
    print("written", args.out / "index.json")


if __name__ == "__main__":
    main()
