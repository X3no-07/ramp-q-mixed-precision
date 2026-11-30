"""Cross-check: does folding BatchNorm into the convolutions change the local G1 result?

The board deploys the BatchNorm-folded graph, because TensorRT 8.5 cannot build the
unfolded explicit Q/DQ graph (82 of the 88 convolutions would carry no bias).  Folding changes
the weights that get quantized, so the local simulation is repeated here on the folded model
with the very same frozen calibration ranges.  The comparison uses the frozen matcher and the
frozen test-dev cohort, exactly like the original draw.

The result tells you which local number the board measurement should be read against.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
CLOUD_BUNDLE = (
    PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
)
STAGE04 = PROJECT / "04_研究路线与下一阶段"
CALIBRATION_ROOT = STAGE04 / "artifacts" / "visdrone_mse_calibration_size"
sys.path.insert(0, str(CLOUD_BUNDLE))
sys.path.insert(0, str(CLOUD_BUNDLE / "lib"))
sys.path.insert(0, str(STAGE04 / "scripts"))
sys.path.insert(0, str(STAGE / "scripts"))

import g2_common  # noqa: E402
import core  # noqa: E402
import gate0  # noqa: E402
import visdrone_matched_fp as replay  # noqa: E402


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_fused_model():
    import torch
    from ultralytics.nn.tasks import DetectionModel

    arch = core.read(CLOUD_BUNDLE / "assets" / "architecture.json")
    with contextlib.redirect_stdout(io.StringIO()):
        model = DetectionModel(arch["cfg"], ch=3, nc=10, verbose=False)
    state = torch.load(CLOUD_BUNDLE / "assets" / "state.pt", map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    model.names = dict(enumerate(arch["names"]))
    model.float().eval().requires_grad_(False)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fuse()
    model.float().eval().requires_grad_(False)
    require(sum(isinstance(layer, torch.nn.BatchNorm2d) for layer in model.modules()) == 0,
            "BatchNorm layers survived the fusion")
    return model


def load_ranges(draw: int):
    contract = g2_common.read_json(Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\evaluation\contract.json"))
    seed = {1: 20261123, 2: 20261124, 3: 20261125}[draw]
    expected = next(row["ranges_sha256"] for row in contract["draws"] if row["seed"] == seed)
    for run in sorted(CALIBRATION_ROOT.glob("*_full_*")):
        path = run / "mse_512.json"
        if not path.is_file():
            continue
        try:
            inputs = g2_common.read_json(run / "inputs.json")
        except Exception:
            continue
        if inputs.get("seed") != seed or inputs.get("calibration_sizes") != [64, 512]:
            continue
        if g2_common.sha256_file(path) != expected:
            continue
        payload = g2_common.read_json(path)
        require(payload["images"] == 512 and len(payload["max_abs"]) == 88, "Unexpected calibration payload")
        return run.name, payload["max_abs"]
    raise RuntimeError("No calibration run reproduces the contracted ranges for seed %d" % seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "fused_local_check")
    args = parser.parse_args()

    import torch

    run_name, maxima = load_ranges(args.draw)
    print("calibration run:", run_name, flush=True)

    model = build_fused_model()
    wrappers = gate0.install_qdq_wrappers(model, maxima)
    require(sum(wrapper.group == "G1" for wrapper in wrappers) == 6, "G1 must hold six convolutions")

    task = core.read(CLOUD_BUNDLE / "task.json")
    members = task["members"]
    require(len(members) == 1610, "Unexpected evaluation cohort size")

    arms = {"fp32": "fp32", "int8": "q_all", "g1": "r_only:G1"}
    entries = {arm: [] for arm in arms}
    fixed_hits = {arm: [] for arm in arms}
    fixed_fp = {arm: [] for arm in arms}
    fixed_count = {arm: [] for arm in arms}
    started = time.time()

    with torch.inference_mode(), zipfile.ZipFile(CLOUD_BUNDLE / "assets" / "testdev.zip") as labels:
        for index, member in enumerate(members, 1):
            blob = labels.read(member["image"])
            tensor, params, shape = None, None, None
            import cv2

            image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            require(image is not None, "Cannot decode the test-dev image")
            canvas, params = g2_common.letterbox(image)
            tensor = torch.from_numpy(g2_common.image_tensor(canvas))
            width, height = image.shape[1], image.shape[0]
            require((height, width) == (member["height"], member["width"]), "Evaluation image shape mismatch")

            annotation = labels.read(member["annotation"])
            ground_truth = replay.reference.parse_ground_truth(annotation.decode("utf-8-sig"), member["image_id"])
            integral = replay.reference._ignore_integral(ground_truth, width, height)
            positives, ignored = replay.prepare_targets(ground_truth, width, height, integral)

            for arm, configuration in arms.items():
                gate0.enable_configuration(wrappers, configuration)
                raw = model(tensor)[0].detach().numpy()
                require(raw.shape == (1, 14, 8400) and np.isfinite(raw).all(), "Unexpected raw output")
                detections, anchors = g2_common.decode_raw(raw)
                boxes = g2_common.restore_boxes(detections, anchors, params)
                prepared = replay.prepare_detections(boxes, anchors, boxes[:, 4].astype(np.float32),
                                                     positives, ignored, width, height, integral)
                selected = boxes[:, 4] >= replay.CONFIDENCE
                hits, false_positives = prepared.match(selected)
                entries[arm].append(prepared)
                fixed_hits[arm].append(hits)
                fixed_fp[arm].append(false_positives)
                fixed_count[arm].append(int(np.count_nonzero(selected)))
            if index % 200 == 0 or index == len(members):
                print("inference %d/%d  %.1f s" % (index, len(members), time.time() - started), flush=True)

    fixed = {arm: replay.Evaluation(fixed_hits[arm], np.array(fixed_fp[arm]), np.array(fixed_count[arm]))
             for arm in arms}
    budget = int(fixed["fp32"].fp.sum())
    print("FP32 false positives at 0.25:", budget, flush=True)

    operating = {}
    masks = {}
    for arm in arms:
        items = entries[arm]
        scores = [item.scores for item in items]
        if arm == "fp32":
            cutoff, point = {"cutoff": replay.CONFIDENCE, "tie_prefix": None}, fixed["fp32"]
        else:
            cutoff, point = replay.match_false_positives(items, scores, budget)
        operating[arm] = {"hits": int(sum(np.count_nonzero(h) for h in point.hits)),
                          "fp": int(point.fp.sum()), "detections": int(point.counts.sum()), **cutoff}
        masks[arm] = np.concatenate(point.hits)
        print("  %-6s matched FP: hits=%d fp=%d cutoff=%.8f"
              % (arm, operating[arm]["hits"], operating[arm]["fp"], operating[arm].get("cutoff") or 0.0), flush=True)

    gain = ~masks["int8"] & masks["g1"]
    loss = masks["int8"] & ~masks["g1"]
    reference = masks["fp32"]
    result = {
        "schema": "rampq.gate2.fused_local_check/v1",
        "status": "completed",
        "draw": args.draw,
        "calibration_run": run_name,
        "model": "BatchNorm folded into the convolutions (the graph the board deploys)",
        "cohort": "VisDrone2019-DET test-dev",
        "images": len(members),
        "eligible_targets": int(sum(item.target_count for item in entries["fp32"])),
        "fp32_budget": budget,
        "operating_points": operating,
        "g1_minus_int8": {
            "total_true_positive_delta": int(gain.sum() - loss.sum()),
            "gained": int(gain.sum()),
            "lost": int(loss.sum()),
            "fp32_hit_gained": int((reference & gain).sum()),
            "fp32_hit_lost": int((reference & loss).sum()),
        },
        "note": ("Compare with the unfolded local result for the same draw: the board measures the "
                 "folded deployment, so the board delta should be read against this number, not "
                 "against the unfolded one."),
    }
    g2_common.write_json(args.output / ("fused_local_check_draw%d.json" % args.draw), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
