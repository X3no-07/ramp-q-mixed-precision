"""Check whether the INT8 engine's score error is a pure constant scale factor."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/nvidia/rampq/gate2")
import g2_common
import g2_board_engine

root = Path("/home/nvidia/rampq/gate2")
rows = [json.loads(line) for line in (root / "image_list.jsonl").read_text().splitlines() if line.strip()]

outputs = {}
for index in range(3):
    blob = (root / rows[index]["path"]).read_bytes()
    tensor, params = g2_common.preprocess(blob)
    for config in ("fp16", "int8_d1"):
        engine = g2_board_engine.LoadedEngine(root / "engines" / config / "model.engine", config)
        outputs.setdefault(index, {})[config] = engine.infer(tensor)[0]
        del engine

for index in range(3):
    fp16 = outputs[index]["fp16"]
    int8 = outputs[index]["int8_d1"]
    fs = fp16[4:14]
    isc = int8[4:14]
    strong = fs > 0.2
    ratios = (fs[strong] / isc[strong]) if strong.any() else np.array([])
    print("### image %d  strong anchors: %d" % (index, strong.sum()))
    if ratios.size:
        print("   ratio fp16/int8 : min=%.6f max=%.6f mean=%.6f std=%.3g" % (
            ratios.min(), ratios.max(), ratios.mean(), ratios.std()))
        print("   ratio unique (rounded 6dp):", np.unique(np.round(ratios, 6))[:6])
    fb = fp16[0:4]
    ib = int8[0:4]
    print("   box abs diff: max=%.4f mean=%.4f" % (np.abs(fb - ib).max(), np.abs(fb - ib).mean()))
    print("   score max: fp16=%.6g int8=%.6g" % (fs.max(), isc.max()))
    print("   score sum: fp16=%.6g int8=%.6g  ratio=%.6f" % (
        fs.sum(), isc.sum(), fs.sum() / max(isc.sum(), 1e-30)))
