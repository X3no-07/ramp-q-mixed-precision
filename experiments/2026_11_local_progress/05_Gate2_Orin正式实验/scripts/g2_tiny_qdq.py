"""Build a tiny Q/DQ network that reproduces the score-scale bug in minutes, not hours.

The pattern is the one the deployment graph uses: Clip -> QuantizeLinear -> DequantizeLinear on
every convolution input, QuantizeLinear -> DequantizeLinear on every weight, a convolution
without bias, a Sigmoid, and a float graph output.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "tiny_qdq"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import onnx
from onnx import helper, numpy_helper
import torch


def build() -> None:
    torch.manual_seed(0)
    # Two convolutions: 3 -> 8 -> 1, then a Sigmoid.  The final convolution has no bias.
    conv1_w = torch.randn(8, 3, 3, 3) * 0.2
    conv2_w = torch.randn(1, 8, 1, 1) * 0.3
    nodes = []
    initializers = []

    def const(name, array):
        initializers.append(numpy_helper.from_array(np.asarray(array), name=name))
        return name

    # --- conv1 with the explicit Q/DQ sandwich on input and weight ---
    a1 = const("a1_scale", np.float32(0.05))
    z1 = const("a1_zero", np.int8(0))
    w1 = const("conv1_w", conv1_w.numpy())
    ws1 = const("w1_scale", (np.abs(conv1_w.numpy()).reshape(8, -1).max(axis=1) / 127).astype(np.float32))
    wz1 = const("w1_zero", np.zeros(8, dtype=np.int8))
    cmin1 = const("c1_min", np.float32(-127 * 0.05))
    cmax1 = const("c1_max", np.float32(127 * 0.05))
    nodes.append(helper.make_node("Clip", ["images", "c1_min", "c1_max"], ["c1"], name="c1_clip"))
    nodes.append(helper.make_node("QuantizeLinear", ["c1", "a1_scale", "a1_zero"], ["c1q"], name="c1_q"))
    nodes.append(helper.make_node("DequantizeLinear", ["c1q", "a1_scale", "a1_zero"], ["c1d"], name="c1_dq"))
    nodes.append(helper.make_node("QuantizeLinear", ["conv1_w", "w1_scale", "w1_zero"], ["w1q"],
                                  name="w1_q", axis=0))
    nodes.append(helper.make_node("DequantizeLinear", ["w1q", "w1_scale", "w1_zero"], ["w1d"], name="w1_dq", axis=0))
    nodes.append(helper.make_node("Conv", ["c1d", "w1d"], ["h1"], name="conv1", pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1], group=1))
    nodes.append(helper.make_node("Sigmoid", ["h1"], ["s1"], name="sig1"))

    # --- conv2: no bias, its input is quantized with a per-tensor scale ---
    a2 = const("a2_scale", np.float32(0.08))
    z2 = const("a2_zero", np.int8(0))
    const("conv2_w", conv2_w.numpy())
    ws2 = const("w2_scale", np.asarray([np.abs(conv2_w.numpy()).max() / 127], dtype=np.float32))
    wz2 = const("w2_zero", np.zeros(1, dtype=np.int8))
    cmin2 = const("c2_min", np.float32(-127 * 0.08))
    cmax2 = const("c2_max", np.float32(127 * 0.08))
    nodes.append(helper.make_node("Clip", ["s1", "c2_min", "c2_max"], ["c2"], name="c2_clip"))
    nodes.append(helper.make_node("QuantizeLinear", ["c2", "a2_scale", "a2_zero"], ["c2q"], name="c2_q"))
    nodes.append(helper.make_node("DequantizeLinear", ["c2q", "a2_scale", "a2_zero"], ["c2d"], name="c2_dq"))
    nodes.append(helper.make_node("QuantizeLinear", ["conv2_w", "w2_scale", "w2_zero"], ["w2q"],
                                  name="w2_q", axis=0))
    nodes.append(helper.make_node("DequantizeLinear", ["w2q", "w2_scale", "w2_zero"], ["w2d"], name="w2_dq", axis=0))
    nodes.append(helper.make_node("Conv", ["c2d", "w2d"], ["logit"], name="conv2", pads=[0, 0, 0, 0], strides=[1, 1], dilations=[1, 1], group=1))
    nodes.append(helper.make_node("Sigmoid", ["logit"], ["score"], name="sig2"))

    graph = helper.make_graph(
        nodes, "tiny_qdq",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("score", onnx.TensorProto.FLOAT, [1, 1, 32, 32])],
        initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(OUT / "tiny_qdq.onnx"))

    # Reference output with ONNX Runtime so the board result can be compared exactly.
    import onnxruntime as ort

    rng = np.random.default_rng(7)
    images = rng.random((1, 3, 32, 32), dtype=np.float32)
    np.save(OUT / "input.npy", images)
    session = ort.InferenceSession(str(OUT / "tiny_qdq.onnx"), providers=["CPUExecutionProvider"])
    reference = session.run(None, {"images": images})[0]
    np.save(OUT / "reference.npy", reference)
    print("tiny model written:", OUT / "tiny_qdq.onnx")
    print("reference score range:", reference.min(), reference.max())


if __name__ == "__main__":
    build()
