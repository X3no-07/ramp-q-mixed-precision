"""Compare every Conv output between the ONNX Q/DQ graph and the PyTorch Q/DQ simulation."""

from __future__ import annotations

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
sys.path.insert(0, str(STAGE / "scripts"))

import core  # noqa: E402
import gate0  # noqa: E402
import g2_common  # noqa: E402


def main() -> None:
    import onnx
    import onnxruntime as ort
    from onnx import helper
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

    maxima = core.read(DRAW / "activation_ranges.json")
    wrappers = gate0.install_qdq_wrappers(model, maxima)
    gate0.enable_configuration(wrappers, "q_all")
    by_name = {wrapper.name: wrapper for wrapper in wrappers}

    captured = {}
    supplied = {}
    handles = []
    for name, wrapper in by_name.items():
        handles.append(wrapper.register_forward_hook(
            lambda _m, _a, out, n=name: captured.__setitem__(n, out.detach().numpy())))
        handles.append(wrapper.register_forward_pre_hook(
            lambda _m, args, n=name: supplied.__setitem__(n, args[0].detach().numpy())))
    with torch.inference_mode():
        model(input_tensor)
    for handle in handles:
        handle.remove()

    graph = onnx.load(str(DRAW / "model_int8.onnx")).graph
    module_by_node = {row["onnx_node"]: row["pytorch_module"]
                      for row in core.read(DRAW / "module_map.json")["mapping"]}
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"]
    dq_nodes = {node.name: node for node in graph.node
                if node.op_type == "DequantizeLinear" and node.name.endswith("_ActivationDQ")}
    clip_nodes = {node.name: node for node in graph.node
                  if node.op_type == "Clip" and node.name.endswith("_Clip")}

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    probe = onnx.load(str(DRAW / "model_int8.onnx"))
    wanted = []
    for node in conv_nodes:
        wanted.append(node.output[0])
        wanted.append(node.input[0])
        clip = clip_nodes.get(node.input[0].rsplit("_a_dq", 1)[0] + "_Clip")
        if clip is not None:
            wanted.append(clip.output[0])
    wanted = list(dict.fromkeys(wanted))
    for name in wanted:
        probe.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    session = ort.InferenceSession(probe.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    values = dict(zip(wanted, session.run(wanted, {"images": tensor})))

    print("=== per-conv comparison (ONNX Q/DQ graph vs PyTorch Q/DQ simulation) ===")
    flip_counts = []
    for node in conv_nodes:
        module_name = module_by_node[node.name]
        onnx_output = values[node.output[0]]
        torch_output = captured[module_name]
        scale = max(maxima[module_name] / 127.0, 1e-12)
        output_difference = np.abs(onnx_output.astype(np.float64) - torch_output.astype(np.float64)).max(initial=0.0)
        output_scale = max(float(np.abs(torch_output).max(initial=0.0)), 1e-9)

        onnx_input = values[node.input[0]]
        torch_input = supplied[module_name]
        expected_input = np.clip(
            np.round(torch_input.astype(np.float64) / scale) * scale, -127 * scale, 127 * scale)
        input_difference = np.abs(onnx_input.astype(np.float64) - expected_input).max(initial=0.0)
        flipped = int(np.count_nonzero(
            np.abs(onnx_input.astype(np.float64) - expected_input) > 0.5 * scale))
        flip_counts.append((module_name, flipped, int(onnx_input.size)))

        flag = ""
        if input_difference > 1e-6 or output_difference > 1e-4 * output_scale:
            flag = "   <== DIVERGES"
        print(f"  {module_name:28s} in_maxdiff={input_difference:.10f} ({input_difference / scale:+.4f} steps) "
              f"flipped={flipped}/{onnx_input.size} out_maxdiff={output_difference:.8f} rel={output_difference / output_scale:.6f}{flag}")
        if flag:
            break

    # Decisive test of the graph semantics: drive the PyTorch convolution with the exact
    # tensor the ONNX graph produced and compare only the convolution arithmetic.
    print("\n=== decisive test: same inputs, compare only the conv arithmetic ===")
    worst = 0.0
    for node in conv_nodes[:8]:
        module_name = module_by_node[node.name]
        onnx_output = values[node.output[0]]
        onnx_input = values[node.input[0]]
        wrapper = by_name[module_name]
        with torch.inference_mode():
            reference = torch.nn.functional.conv2d(
                torch.from_numpy(onnx_input.astype(np.float32)),
                wrapper.quantized_weight,
                wrapper.original.bias,
                wrapper.original.stride,
                wrapper.original.padding,
                wrapper.original.dilation,
                wrapper.original.groups,
            ).numpy()
        difference = np.abs(onnx_output.astype(np.float64) - reference.astype(np.float64)).max(initial=0.0)
        relative = difference / max(float(np.abs(reference).max(initial=0.0)), 1e-9)
        worst = max(worst, relative)
        print(f"  {module_name:28s} conv-only maxdiff={difference:.9f} rel={relative:.9f}")
    print(f"  worst relative conv-only difference over the first 8 convolutions: {worst:.9f}")


if __name__ == "__main__":
    main()
