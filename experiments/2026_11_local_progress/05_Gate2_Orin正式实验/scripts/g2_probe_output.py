"""Compare the raw engine output of the floating-point and INT8 engines on one image."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/nvidia/rampq/gate2")
import g2_common
import g2_board_engine

root = Path("/home/nvidia/rampq/gate2")
rows = [json.loads(line) for line in (root / "image_list.jsonl").read_text().splitlines() if line.strip()]
blob = (root / rows[0]["path"]).read_bytes()
tensor, params = g2_common.preprocess(blob)

for config in ("fp16", "int8_d1", "int8_g1_d1"):
    engine = g2_board_engine.LoadedEngine(root / "engines" / config / "model.engine", config)
    raw = engine.infer(tensor)
    boxes = raw[0, 0:4]
    scores = raw[0, 4:14]
    print("### %s  shape=%s api=%s" % (config, raw.shape, engine.execution_api))
    print("   boxes : min=%.6g max=%.6g mean=%.6g absmax=%.6g" % (
        boxes.min(), boxes.max(), boxes.mean(), np.abs(boxes).max()))
    print("   scores: min=%.6g max=%.6g mean=%.6g  max over anchors=%.6g" % (
        scores.min(), scores.max(), scores.mean(), scores.max(axis=0).max()))
    print("   score p99.9=%.6g  n_above_0.001=%d  n_above_0.01=%d" % (
        np.percentile(scores, 99.9), int((scores.max(axis=0) > 0.001).sum()),
        int((scores.max(axis=0) > 0.01).sum())))
    print("   finite:", bool(np.isfinite(raw).all()))
    detections, anchors = g2_common.decode_raw(raw)
    print("   NMS candidates: %d" % detections.shape[0])
    del engine
