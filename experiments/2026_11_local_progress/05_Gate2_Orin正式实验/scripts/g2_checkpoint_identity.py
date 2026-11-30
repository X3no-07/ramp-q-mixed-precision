"""Check whether the frozen Gate 2 checkpoint is the same weights as the historical Gate 0.5 weights.

The historical Gate 0.5 engines were built from ``artifacts/jetson_fp16_smoke_20261016_v1/best.pt``
and ``artifacts/jetson_trt_fp16_20261016_v1/model.onnx``.  The current experiment uses the frozen
bundle ``assets/state.pt`` + ``assets/architecture.json``.  Those are different file formats, so a
file hash comparison cannot decide the question: the Conv2d weights themselves have to be compared.

Outputs ``checkpoint_identity.json`` with one row per Conv2d: maximum absolute weight difference
and maximum absolute bias difference between the two checkpoints, plus the G1 group of each layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
HISTORICAL_ARTIFACTS = PROJECT / "02_Gate05_Orin部署验证" / "artifacts"
HISTORICAL_BEST = HISTORICAL_ARTIFACTS / "jetson_fp16_smoke_20261016_v1" / "best.pt"
HISTORICAL_ONNX = HISTORICAL_ARTIFACTS / "jetson_trt_fp16_20261016_v1" / "model.onnx"

CLOUD_BUNDLE = (
    PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
)
BUNDLE_STATE = CLOUD_BUNDLE / "assets" / "state.pt"
BUNDLE_ARCH = CLOUD_BUNDLE / "assets" / "architecture.json"
BUNDLE_LIB = CLOUD_BUNDLE / "lib"

# SHA-256 values frozen in the AU-AIR external evaluation contract.
EXPECTED_STATE_SHA256 = "4dd6627f2dd0f58982268c5fda1c7731f8d3f3b86c7b3e8ced5d8d7cd1b3ca27"
EXPECTED_ARCH_SHA256 = "45b7999402aa8c22e8b5e4c269ffad2b4e6ae3399882081c9295d7ba13bd4b48"
EXPECTED_GATE0_SHA256 = "f3c4d80658b79ae685e569b37c5ea89af9e6e9dd4a63ce86aff2806a7fcc5adb"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_current_model():
    """Build the frozen unfused detector and load the frozen state dictionary."""
    sys.path.insert(0, str(BUNDLE_LIB))
    import gate0  # noqa: E402  (frozen library, path fixed above)

    import contextlib
    import io

    arch = json.loads(BUNDLE_ARCH.read_text(encoding="utf-8"))
    from ultralytics.nn.tasks import DetectionModel

    with contextlib.redirect_stdout(io.StringIO()):
        model = DetectionModel(arch["cfg"], ch=3, nc=10, verbose=False)
    state = torch.load(BUNDLE_STATE, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    model.names = dict(enumerate(arch["names"]))
    model.float().eval().requires_grad_(False)
    batch_norm_count = sum(isinstance(layer, nn.BatchNorm2d) for layer in model.modules())
    require(batch_norm_count == 81, f"Unexpected unfused BatchNorm count: {batch_norm_count}")
    convs = gate0.list_conv_modules(model)
    require(len(convs) == 88, f"Unexpected Conv2d count: {len(convs)}")
    require(sum(group == "G1" for _, _, group in convs) == 6, "G1 must hold exactly 6 Conv2d modules")
    return model, convs, gate0


def load_historical_model(gate0):
    """Load the historical YOLO checkpoint and fold BatchNorm, exactly as Gate 0.5 did."""
    require(HISTORICAL_BEST.is_file(), f"Missing historical checkpoint: {HISTORICAL_BEST}")
    historical = gate0.load_fused_model(HISTORICAL_BEST, torch.device("cpu"))
    convs = gate0.list_conv_modules(historical)
    require(len(convs) == 88, f"Unexpected historical Conv2d count: {len(convs)}")
    return historical, convs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "checkpoint_identity")
    args = parser.parse_args()

    require(sha256(BUNDLE_STATE) == EXPECTED_STATE_SHA256, "Frozen state.pt does not match the contract")
    require(sha256(BUNDLE_ARCH) == EXPECTED_ARCH_SHA256, "Frozen architecture.json does not match the contract")
    require(sha256(BUNDLE_LIB / "gate0.py") == EXPECTED_GATE0_SHA256, "Frozen gate0.py does not match the contract")

    current, current_convs, gate0 = load_current_model()
    historical, historical_convs = load_historical_model(gate0)

    current_by_name = {name: (module, group) for name, module, group in current_convs}
    historical_by_name = {name: (module, group) for name, module, group in historical_convs}
    require(set(current_by_name) == set(historical_by_name),
            "The two checkpoints expose different Conv2d module names")

    rows = []
    identical = 0
    for name in sorted(current_by_name):
        module, group = current_by_name[name]
        other, other_group = historical_by_name[name]
        require(group == other_group, f"Group assignment differs for {name}")
        weight_difference = float(np.abs(
            module.weight.detach().numpy().astype(np.float64)
            - other.weight.detach().numpy().astype(np.float64)
        ).max())
        if module.bias is None or other.bias is None:
            bias_difference = None
        else:
            bias_difference = float(np.abs(
                module.bias.detach().numpy().astype(np.float64)
                - other.bias.detach().numpy().astype(np.float64)
            ).max())
        exact = weight_difference == 0.0 and (bias_difference is None or bias_difference == 0.0)
        identical += int(exact)
        rows.append({
            "pytorch_module": name,
            "group": group,
            "weight_max_abs_difference": weight_difference,
            "bias_max_abs_difference": bias_difference,
            "bitwise_identical": exact,
        })

    max_weight_difference = max(row["weight_max_abs_difference"] for row in rows)
    max_bias_difference = max(
        (row["bias_max_abs_difference"] for row in rows if row["bias_max_abs_difference"] is not None),
        default=0.0,
    )
    historical_onnx_sha = sha256(HISTORICAL_ONNX) if HISTORICAL_ONNX.is_file() else None

    payload = {
        "schema": "rampq.gate2.checkpoint_identity/v1",
        "current": {
            "state_pt": str(BUNDLE_STATE),
            "state_pt_sha256": EXPECTED_STATE_SHA256,
            "architecture_json_sha256": EXPECTED_ARCH_SHA256,
            "gate0_py_sha256": EXPECTED_GATE0_SHA256,
            "conv_count": len(rows),
            "batchnorm_count": 81,
            "fused": False,
        },
        "historical_gate05": {
            "best_pt": str(HISTORICAL_BEST),
            "best_pt_sha256": sha256(HISTORICAL_BEST) if HISTORICAL_BEST.is_file() else None,
            "model_onnx": str(HISTORICAL_ONNX),
            "model_onnx_sha256": historical_onnx_sha,
            "conv_count": len(historical_by_name),
            "fused": True,
        },
        "comparison": {
            "layers_compared": len(rows),
            "layers_bitwise_identical": identical,
            "max_abs_weight_difference": max_weight_difference,
            "max_abs_bias_difference": max_bias_difference,
            "same_weights": identical == len(rows),
            "note": (
                "The current checkpoint keeps BatchNorm separate (81 BatchNorm2d) while the historical "
                "checkpoint was exported after BatchNorm folding, so a non-zero difference here is "
                "expected whenever the two represent the same trained weights."
            ),
        },
        "g1_layers": [row["pytorch_module"] for row in rows if row["group"] == "G1"],
        "per_layer": rows,
        "historical_engine_compatibility": {
            "verdict": "SEPARATE_ARTIFACT_SET",
            "reason": (
                "The Gate 0.5 engines were compiled from a different ONNX file and a different "
                "calibration, so they are not reused as engines. They are kept only as deployment "
                "history; every engine in this experiment is rebuilt from the frozen checkpoint and "
                "the frozen per-draw calibration ranges."
            ),
            "historical_engine_source_onnx_sha256": historical_onnx_sha,
        },
    }
    write_json(args.output / "checkpoint_identity.json", payload)
    print(json.dumps({
        "layers_compared": len(rows),
        "layers_bitwise_identical": identical,
        "max_abs_weight_difference": max_weight_difference,
        "max_abs_bias_difference": max_bias_difference,
        "g1_layers": payload["g1_layers"],
        "output": str(args.output / "checkpoint_identity.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
