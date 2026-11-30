"""Prove that the shared Gate 2 core reproduces the frozen local pipeline exactly.

Two things have to match bit-for-bit between the Windows PC and the Orin NX, otherwise the
board result is not comparable with the frozen local simulation:

1. the preprocessed 640x640 input tensor, and
2. the post-NMS candidate set (boxes, scores, classes and anchor identities).

This script runs the frozen bundle implementation (``LocalEngine.input`` and
``qualify_gate1_float_baseline.guarded_nms``) next to ``g2_common`` and reports the exact
differences.  It is the local half of the board equivalence check; the board half is
``g2_board_check_equivalence.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
CLOUD_BUNDLE = (
    PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
)
sys.path.insert(0, str(STAGE / "scripts"))
sys.path.insert(0, str(CLOUD_BUNDLE / "lib"))
sys.path.insert(0, str(CLOUD_BUNDLE))
sys.path.insert(0, str(PROJECT / "04_研究路线与下一阶段" / "scripts"))

import g2_common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "equivalence")
    args = parser.parse_args()

    import core  # frozen bundle core
    import qualify_gate1_float_baseline as Q
    import gate0
    import torch
    import visdrone_mse_calibration_size as local

    engine = local.LocalEngine()
    ranges = core.read(CLOUD_BUNDLE / "assets" / "abs0.json")
    maxima = ranges["max_abs"] if isinstance(ranges, dict) and "max_abs" in ranges else ranges
    wrappers = gate0.install_qdq_wrappers(engine.model, maxima)
    gate0.enable_configuration(wrappers, "q_all")

    task = core.read(CLOUD_BUNDLE / "task.json")
    members = task["members"][:args.samples]

    rows = []
    tensor_mismatch = 0
    detection_mismatch = 0
    with torch.inference_mode(), zipfile.ZipFile(CLOUD_BUNDLE / "assets" / "testdev.zip") as archive:
        for member in members:
            blob = archive.read(member["image"])
            raw = engine.predict(engine.input(blob)[0])

            frozen_tensor, frozen_params, _ = engine.input(blob)
            mine_tensor, mine_params = g2_common.preprocess(blob)
            frozen_array = frozen_tensor.cpu().numpy()
            tensor_equal = bool(np.array_equal(frozen_array, mine_tensor))
            params_equal = (
                frozen_params["left"] == mine_params["left"]
                and frozen_params["top"] == mine_params["top"]
                and float(frozen_params["ratio"][0]) == float(mine_params["ratio"][0])
            )

            frozen_detections, frozen_indexes = Q.guarded_nms(core.non_max_suppression, torch.from_numpy(raw))
            frozen_rows, _ = Q.restored_predictions(
                frozen_detections[0].numpy(), frozen_indexes[0].numpy(), frozen_params,
                member["image_id"], "q_all",
            )
            mine_detections, mine_anchors = g2_common.decode_raw(raw)
            mine_rows = g2_common.restore_boxes(mine_detections, mine_anchors, mine_params)
            frozen_array = np.array(
                [row["bbox_xywh"] + [row["score"], row["category"]] for row in frozen_rows], dtype=np.float64
            ).reshape(-1, 6)
            frozen_anchors = np.array([row["raw_anchor_index"] for row in frozen_rows], dtype=np.int64)

            same_count = frozen_array.shape[0] == mine_rows.shape[0]
            same_anchors = bool(np.array_equal(frozen_anchors, mine_anchors))
            if same_count:
                same_boxes = bool(np.array_equal(frozen_array[:, :4], mine_rows[:, :4]))
                same_scores = bool(np.array_equal(frozen_array[:, 4], mine_rows[:, 4]))
                same_classes = bool(np.array_equal(frozen_array[:, 5], mine_rows[:, 5]))
                max_box_difference = float(np.abs(frozen_array[:, :4] - mine_rows[:, :4]).max(initial=0.0))
                max_score_difference = float(np.abs(frozen_array[:, 4] - mine_rows[:, 4]).max(initial=0.0))
            else:
                same_boxes = same_scores = same_classes = False
                max_box_difference = max_score_difference = None

            exact = bool(tensor_equal and params_equal and same_count and same_anchors and same_boxes
                         and same_scores and same_classes)
            tensor_mismatch += int(not (tensor_equal and params_equal))
            detection_mismatch += int(not exact)
            rows.append({
                "image_id": member["image_id"],
                "input_tensor_bitwise_identical": tensor_equal,
                "letterbox_params_identical": params_equal,
                "frozen_detection_count": int(frozen_array.shape[0]),
                "shared_core_detection_count": int(mine_rows.shape[0]),
                "anchor_identities_identical": same_anchors,
                "boxes_bitwise_identical": same_boxes,
                "scores_bitwise_identical": same_scores,
                "classes_bitwise_identical": same_classes,
                "max_abs_box_difference": max_box_difference,
                "max_abs_score_difference": max_score_difference,
                "exact_match": exact,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    report = {
        "schema": "rampq.gate2.shared_core_equivalence/v1",
        "samples": len(rows),
        "input_tensor_mismatches": tensor_mismatch,
        "detection_mismatches": detection_mismatch,
        "status": "EXACT_MATCH" if tensor_mismatch == 0 and detection_mismatch == 0 else "MISMATCH",
        "frozen_reference": {
            "bundle": str(CLOUD_BUNDLE),
            "core_py_sha256": g2_common.sha256_file(CLOUD_BUNDLE / "core.py"),
            "gate0_py_sha256": g2_common.sha256_file(CLOUD_BUNDLE / "lib" / "gate0.py"),
            "qualify_sha256": g2_common.sha256_file(CLOUD_BUNDLE / "lib" / "qualify_gate1_float_baseline.py"),
            "nms_parameters": {
                "conf_thres": g2_common.CONF_FLOOR, "iou_thres": g2_common.IOU_THRESH,
                "agnostic": False, "multi_label": False, "max_det": g2_common.MAX_DET,
                "nc": g2_common.NC, "max_nms": g2_common.MAX_NMS, "max_wh": g2_common.MAX_WH,
            },
            "letterbox": {
                "imgsz": 640, "auto": False, "scale_fill": False, "scaleup": True,
                "center": True, "stride": 32, "padding_value": 114, "interpolation": "INTER_LINEAR",
            },
        },
        "shared_core_sha256": g2_common.sha256_file(STAGE / "scripts" / "g2_common.py"),
        "rows": rows,
    }
    g2_common.write_json(args.output / "preprocessing_nms_equivalence.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))
    if report["status"] != "EXACT_MATCH":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
