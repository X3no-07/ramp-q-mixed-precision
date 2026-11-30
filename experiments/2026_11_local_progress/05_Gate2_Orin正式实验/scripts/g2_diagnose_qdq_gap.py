"""Locate where the exported Q/DQ graph departs from the frozen PyTorch Q/DQ simulation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
BUNDLE = PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
DRAW = STAGE / "artifacts" / "onnx" / "draw1"
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(BUNDLE / "lib"))
sys.path.insert(0, str(PROJECT / "04_研究路线与下一阶段" / "scripts"))
sys.path.insert(0, str(STAGE / "scripts"))

import core  # noqa: E402
import gate0  # noqa: E402
import g2_common  # noqa: E402


def main() -> None:
    import onnxruntime as ort
    from ultralytics.nn.tasks import DetectionModel

    arch = core.read(BUNDLE / "assets" / "architecture.json")
    model = DetectionModel(arch["cfg"], ch=3, nc=10, verbose=False)
    model.load_state_dict(
        torch.load(BUNDLE / "assets" / "state.pt", map_location="cpu", weights_only=True)["state_dict"], strict=True
    )
    model.names = dict(enumerate(arch["names"]))
    model.float().eval().requires_grad_(False)

    task = core.read(BUNDLE / "task.json")
    member = task["members"][0]
    with zipfile.ZipFile(BUNDLE / "assets" / "testdev.zip") as archive:
        blob = archive.read(member["image"])
    tensor, _params = g2_common.preprocess(blob)
    input_tensor = torch.from_numpy(tensor)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    def compare(label, reference, path):
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        actual = session.run(None, {"images": tensor})[0]
        difference = np.abs(reference.astype(np.float64) - actual.astype(np.float64))
        box_tolerance = 0.5 + 0.005 * np.abs(reference[:, :4])
        score_tolerance = 0.002 + 0.02 * np.abs(reference[:, 4:])
        print(f"[{label}]")
        print(f"   boxes   max={difference[:, :4].max():.6f} violations={(difference[:, :4] > box_tolerance).sum()}")
        print(f"   scores  max={difference[:, 4:].max():.6f} violations={(difference[:, 4:] > score_tolerance).sum()}")
        print(f"   raw box channel0 max={difference[:, 0].max():.6f} channel3 max={difference[:, 3].max():.6f}")
        return actual

    with torch.inference_mode():
        fp32_reference = model(input_tensor)[0].detach().numpy()
    compare("base ONNX (no QDQ) vs PyTorch FP32", fp32_reference, DRAW / "model_base_unfused.onnx")

    maxima = core.read(DRAW / "activation_ranges.json")
    wrappers = gate0.install_qdq_wrappers(model, maxima)
    gate0.enable_configuration(wrappers, "q_all")
    with torch.inference_mode():
        qdq_reference = model(input_tensor)[0].detach().numpy()
    compare("QDQ ONNX vs PyTorch QDQ", qdq_reference, DRAW / "model_int8.onnx")

    # Per-layer: capture the output of every Conv in PyTorch and the same tensor in ONNX.
    captures = {}
    handles = []
    convs = gate0.list_conv_modules(model)

    def make_hook(name):
        def hook(_module, _args, output):
            captures[name] = output.detach().numpy()
        return hook

    for name, module, _group in convs:
        handles.append(module.register_forward_hook(make_hook(name)))
    with torch.inference_mode():
        model(input_tensor)
    for handle in handles:
        handle.remove()

    import onnx

    graph = onnx.load(str(DRAW / "model_int8.onnx")).graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    from onnx import numpy_helper

    print("\n[per-layer check: first divergence]")
    first_bad = None
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        module_name = node.input[1][: -len(".weight")]
        # The DQ'd weight initializer holds the fake-quantised weights.
        weight_dq = node.input[1]
        weight_scale = numpy_helper.to_array(initializers[node.input[1].rsplit("_w_dq", 1)[0] + "_w_scale"])
        stored = numpy_helper.to_array(initializers[node.input[1]]) if node.input[1] in initializers else None
        if stored is None:
            continue
        original = dict(convs)[module_name].weight.detach().numpy()
        dims = tuple(range(1, original.ndim))
        scale = np.clip(np.abs(original).max(axis=dims), 1e-12, None) / 127.0
        expected = np.round(original / scale.reshape(-1, *([1] * (original.ndim - 1)))) * scale.reshape(
            -1, *([1] * (original.ndim - 1)))
        expected = np.clip(expected, -127 * scale.reshape(-1, *([1] * (original.ndim - 1))),
                           127 * scale.reshape(-1, *([1] * (original.ndim - 1))))
        weight_difference = np.abs(stored - expected).max()
        if first_bad is None and weight_difference > 1e-6:
            first_bad = (module_name, float(weight_difference))
    print("   first conv whose quantised weight differs from the simulation:", first_bad)


if __name__ == "__main__":
    main()
