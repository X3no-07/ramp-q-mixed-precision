"""Export the frozen detector to ONNX and build the explicit Q/DQ graphs for the Orin NX.

The Gate 2 board experiment needs three kinds of graph per calibration draw:

``fp16``
    the plain floating-point graph, used for the FP16 reference engine.
``int8``
    87 of the 88 source Conv2d modules use signed INT8 Q/DQ. The attention PE convolution
    stays floating point in both deployment candidates.
``int8_g1``
    the same graph, except the six G1 convolutions keep their original float weights and
    their unclipped float activation input, exactly like the frozen local ``r_only:G1``
    simulation.

The activation scales come from the frozen ``mse_512.json`` of the matching calibration draw
and are verified byte-for-byte against the SHA-256 values recorded in the AU-AIR evaluation
contract, so no calibration is repeated here.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
CLOUD_BUNDLE = (
    PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
)
CALIBRATION_ROOT = (
    PROJECT / "04_研究路线与下一阶段" / "artifacts" / "visdrone_mse_calibration_size"
)
AU_AIR_CONTRACT = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\evaluation\contract.json")
sys.path.insert(0, str(STAGE / "scripts"))
sys.path.insert(0, str(CLOUD_BUNDLE / "lib"))
sys.path.insert(0, str(CLOUD_BUNDLE))

import g2_common  # noqa: E402

EXPECTED_STATE_SHA256 = "4dd6627f2dd0f58982268c5fda1c7731f8d3f3b86c7b3e8ced5d8d7cd1b3ca27"
EXPECTED_ARCH_SHA256 = "45b7999402aa8c22e8b5e4c269ffad2b4e6ae3399882081c9295d7ba13bd4b48"
EXPECTED_GATE0_SHA256 = "f3c4d80658b79ae685e569b37c5ea89af9e6e9dd4a63ce86aff2806a7fcc5adb"
DRAW_SEEDS = {1: 20261123, 2: 20261124, 3: 20261125}

# TensorRT 8.5 cannot build an implementation for the attention PE convolution in this
# explicit Q/DQ graph ("computeCosts: Could not find any implementation for node
# ... attn.pe.conv"), even though the historical graph has the identical node structure.
# The convolution is a 1x1 on a 20x20 map: 64x64x1x1 MACs per image, about 0.03% of the
# 6.4 GFLOP network, so it is kept in floating point instead of being quantized.
PE_CONV = "model.10.m.0.attn.pe.conv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_frozen_inputs() -> Dict[str, str]:
    files = {
        "assets/state.pt": CLOUD_BUNDLE / "assets" / "state.pt",
        "assets/architecture.json": CLOUD_BUNDLE / "assets" / "architecture.json",
        "lib/gate0.py": CLOUD_BUNDLE / "lib" / "gate0.py",
    }
    digests = {name: g2_common.sha256_file(path) for name, path in files.items()}
    require(digests["assets/state.pt"] == EXPECTED_STATE_SHA256, "Frozen state.pt changed")
    require(digests["assets/architecture.json"] == EXPECTED_ARCH_SHA256, "Frozen architecture.json changed")
    require(digests["lib/gate0.py"] == EXPECTED_GATE0_SHA256, "Frozen gate0.py changed")
    return digests


def resolve_calibration_run(draw: int) -> Tuple[Path, Dict[str, Any], Dict[str, float]]:
    """Locate the calibration draw and verify it against the frozen AU-AIR contract."""
    contract = g2_common.read_json(AU_AIR_CONTRACT)
    by_seed = {row["seed"]: row for row in contract["draws"]}
    seed = DRAW_SEEDS[draw]
    require(seed in by_seed, "The AU-AIR contract does not describe this draw")
    expected_sha = by_seed[seed]["ranges_sha256"]

    candidates = []
    for run in sorted(CALIBRATION_ROOT.glob("*_full_*")):
        ranges_path = run / "mse_512.json"
        inputs_path = run / "inputs.json"
        if not (ranges_path.is_file() and inputs_path.is_file()):
            continue
        try:
            inputs = g2_common.read_json(inputs_path)
        except Exception:
            continue
        if inputs.get("seed") == seed and inputs.get("calibration_sizes") == [64, 512]:
            candidates.append((run, inputs))
    require(candidates, "No calibration run found for seed %d" % seed)

    for run, inputs in candidates:
        ranges_path = run / "mse_512.json"
        if g2_common.sha256_file(ranges_path) != expected_sha:
            continue
        payload = g2_common.read_json(ranges_path)
        require(payload.get("images") == 512, "Unexpected calibration size")
        maxima = payload["max_abs"]
        require(len(maxima) == 88, "Expected 88 calibrated layers")
        require(all(np.isfinite(v) and v > 0 for v in maxima.values()), "Invalid calibration range")
        return run, inputs, maxima
    raise RuntimeError(
        "No calibration run for seed %d reproduces the contracted ranges SHA-256 %s" % (seed, expected_sha)
    )


def build_model(fused: bool = False):
    """Build the frozen detector on CPU.

    ``fused=True`` folds every BatchNorm into its convolution, which is the graph shape
    TensorRT 8.5 accepts for an explicit Q/DQ INT8 network on this board.  The convolution
    module names and therefore the group assignment stay identical in both cases.
    """
    import contextlib as _contextlib
    import torch
    from ultralytics.nn.tasks import DetectionModel

    arch = g2_common.read_json(CLOUD_BUNDLE / "assets" / "architecture.json")
    with _contextlib.redirect_stdout(io.StringIO()):
        model = DetectionModel(arch["cfg"], ch=3, nc=10, verbose=False)
    state = torch.load(CLOUD_BUNDLE / "assets" / "state.pt", map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    model.names = dict(enumerate(arch["names"]))
    model.float().eval().requires_grad_(False)
    if fused:
        with _contextlib.redirect_stdout(io.StringIO()):
            model.fuse()
        model.float().eval().requires_grad_(False)
        remaining = sum(isinstance(layer, torch.nn.BatchNorm2d) for layer in model.modules())
        require(remaining == 0, "BatchNorm layers survived the fusion")
    return model, arch


class Decoded(torch.nn.Module):
    """Expose only the decoded (1, 14, 8400) detector output to the ONNX exporter."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        output = self.model(images)
        return output[0] if isinstance(output, (tuple, list)) else output


def export_base(model, path: Path) -> None:
    """Export the detector itself so the initializer names stay ``model.<...>.weight``.

    The wrapper approach would nest the detector one level deeper and rename every weight to
    ``model.model.<...>.weight``, which breaks the module map that addresses the convolutions.
    Instead the forward is patched in place and restored right after the export.

    Constant folding stays ON.  Two things depend on it:

    * The model must already be BatchNorm-folded, otherwise folding replaces the convolution
      weights with newly created constants named ``onnx::Conv_<n>`` and the name-based module
      map breaks.
    * With folding off the exporter emits the reshape shapes as dynamic ``Concat``/``Gather``
      chains instead of ``Constant`` nodes.  TensorRT 8.5 then cannot fold the reshape in the
      attention block and refuses to build the explicit Q/DQ INT8 graph
      ("Could not find any implementation for node ... attn.pe.conv").  The historical Gate 0.5
      graph was exported with folded constant shapes, which is why it built.
    """
    original_forward = model.forward

    def decoded_forward(images):
        output = original_forward(images)
        return output[0] if isinstance(output, (tuple, list)) else output

    dummy = torch.zeros(1, 3, g2_common.IMGSZ, g2_common.IMGSZ, dtype=torch.float32)
    model.forward = decoded_forward
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                dummy,
                str(path),
                input_names=["images"],
                output_names=["output0"],
                opset_version=13,
                do_constant_folding=True,
                export_params=True,
                dynamic_axes=None,
                dynamo=False,
            )
    finally:
        model.forward = original_forward


def export_native_base(model, path: Path) -> None:
    """Let the native exporter configure the Detect head and forward_split methods."""
    from ultralytics.engine.exporter import Exporter

    model.task = "detect"
    model.pt_path = str(path.with_suffix(".pt"))
    export = Exporter(overrides={
        "format": "onnx", "imgsz": g2_common.IMGSZ, "batch": 1, "device": "cpu",
        "opset": 13, "simplify": False, "dynamic": False, "nms": False,
    })
    result = Path(export(model=model)).resolve()
    require(result == path.resolve(), "Native exporter wrote to an unexpected path")


def module_map(graph, model) -> List[Dict[str, Any]]:
    """Map every ONNX Conv node to its PyTorch module through the weight initializer name."""
    import torch

    from onnx import numpy_helper

    sys.path.insert(0, str(CLOUD_BUNDLE / "lib"))
    import gate0

    convs = {name: (module, group) for name, module, group in gate0.list_conv_modules(model)}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    rows = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        weight_name = node.input[1]
        require(weight_name.endswith(".weight"), "Unexpected weight identity: " + weight_name)
        module_name = weight_name[: -len(".weight")]
        require(module_name in convs, "Unknown Conv module in ONNX: " + module_name)
        module, group = convs[module_name]
        stored = numpy_helper.to_array(initializers[weight_name])
        np.testing.assert_array_equal(stored, module.weight.detach().numpy())
        rows.append({
            "onnx_node": node.name,
            "pytorch_module": module_name,
            "group": group,
            "weight_input": weight_name,
            "bias_input": node.input[2] if len(node.input) > 2 else None,
            "activation_input": node.input[0],
        })
    require(len(rows) == 88, "Expected 88 Conv nodes, found %d" % len(rows))
    require(len({row["pytorch_module"] for row in rows}) == 88, "Duplicate module mapping")
    return rows


def build_qdq_graph(base_model, rows, maxima: Dict[str, float], *, restore_g1: bool,
                    historical_recipe: bool = False):
    """Return a Q/DQ ModelProto for the requested configuration."""
    import onnx
    from onnx import helper, numpy_helper

    model = copy.deepcopy(base_model)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    new_nodes: List[Any] = []
    new_initializers: List[Any] = []
    quantized_rows: List[Dict[str, Any]] = []
    restored_rows: List[Dict[str, Any]] = []

    for node in graph.node:
        if node.op_type != "Conv":
            new_nodes.append(copy.deepcopy(node))
            continue
        row = next(item for item in rows if item["onnx_node"] == node.name)
        module_name = row["pytorch_module"]
        is_g1 = row["group"] == "G1"
        if module_name == PE_CONV:
            # TensorRT 8.5 cannot implement this convolution as INT8 in this graph.
            # It keeps its float weight and its float input, exactly like a restored G1 conv.
            restored_rows.append(row)
            new_nodes.append(copy.deepcopy(node))
            continue
        if restore_g1 and is_g1:
            # Restored G1 convolutions keep their original float weight and their float input.
            restored_rows.append(row)
            replacement = copy.deepcopy(node)
            new_nodes.append(replacement)
            continue

        weight = numpy_helper.to_array(initializers[node.input[1]])
        activation_scale = np.asarray(max(maxima[module_name] / 127.0, 1e-12), dtype=np.float32)
        if historical_recipe:
            weight_maxima = np.abs(weight).max(axis=tuple(range(1, weight.ndim)))
            weight_scale = np.maximum(weight_maxima, np.float32(1e-12)) / np.float32(127)
            weight_qdq_options = {"axis": 0}
        else:
            weight_scale = np.asarray(float(np.abs(weight).max()) / 127.0, dtype=np.float32)
            weight_qdq_options = {}
        bound = np.asarray(activation_scale * np.float32(127.0), dtype=np.float32)
        prefix = "rampq_" + module_name.replace(".", "_")
        constants = {
            "a_scale": activation_scale,
            "a_zero": np.asarray(0, dtype=np.int8),
            "clip_min": np.asarray(-bound, dtype=np.float32),
            "clip_max": np.asarray(bound, dtype=np.float32),
            "w_scale": weight_scale,
            "w_zero": np.zeros_like(weight_scale, dtype=np.int8),
        }
        for suffix, value in constants.items():
            new_initializers.append(numpy_helper.from_array(value, name=prefix + "_" + suffix))

        def named(suffix: str, _prefix: str = prefix) -> str:
            return _prefix + "_" + suffix

        new_nodes.extend([
            helper.make_node("Clip", [node.input[0], named("clip_min"), named("clip_max")],
                             [named("clipped")], name=named("Clip")),
            helper.make_node("QuantizeLinear", [named("clipped"), named("a_scale"), named("a_zero")],
                             [named("a_q")], name=named("ActivationQ")),
            helper.make_node("DequantizeLinear", [named("a_q"), named("a_scale"), named("a_zero")],
                             [named("a_dq")], name=named("ActivationDQ")),
            helper.make_node("QuantizeLinear", [node.input[1], named("w_scale"), named("w_zero")],
                             [named("w_q")], name=named("WeightQ"), **weight_qdq_options),
            helper.make_node("DequantizeLinear", [named("w_q"), named("w_scale"), named("w_zero")],
                             [named("w_dq")], name=named("WeightDQ"), **weight_qdq_options),
        ])
        replacement = copy.deepcopy(node)
        replacement.input[0] = named("a_dq")
        replacement.input[1] = named("w_dq")
        new_nodes.append(replacement)
        quantized_rows.append(dict(row, activation_scale=float(activation_scale),
                                   qdq_prefix=prefix, quantized=True))

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_initializers)

    if historical_recipe:
        onnx.checker.check_model(model, full_check=True)
        return model, quantized_rows, restored_rows

    # Preserve the previous activation-anchor experiment for comparisons. The native
    # recipe above does not add these extra quantizers.
    node_list = list(graph.node)
    rebuilt: List[Any] = []
    anchored_outputs: List[str] = []
    for node in node_list:
        rebuilt.append(node)
        if node.op_type not in ("Sigmoid", "Softmax"):
            continue
        output_name = node.output[0]
        prefix = "rampq_act_" + node.name.replace("/", "_")
        graph.initializer.append(numpy_helper.from_array(
            np.asarray(1.0 / 127.0, dtype=np.float32), name=prefix + "_scale"))
        graph.initializer.append(numpy_helper.from_array(
            np.asarray(0, dtype=np.int8), name=prefix + "_zero"))
        quantized = prefix + "_q"
        dequantized = prefix + "_dq"
        for consumer in node_list:
            if consumer is node:
                continue
            consumer.input[:] = [dequantized if item == output_name else item for item in consumer.input]
        for output in model.graph.output:
            if output.name == output_name:
                output.name = dequantized
        rebuilt.append(helper.make_node("QuantizeLinear", [output_name, prefix + "_scale", prefix + "_zero"],
                                        [quantized], name=quantized))
        rebuilt.append(helper.make_node("DequantizeLinear", [quantized, prefix + "_scale", prefix + "_zero"],
                                        [dequantized], name=dequantized))
        anchored_outputs.append(node.name)
    del graph.node[:]
    graph.node.extend(rebuilt)

    onnx.checker.check_model(model, full_check=True)
    return model, quantized_rows, restored_rows


def graph_semantics_check(graph_path: Path, maxima, restore_g1: bool, fused: bool = False) -> Dict[str, Any]:
    """Drive the PyTorch convolution with the ONNX graph's own tensors.

    This isolates the graph semantics from the numerical chaos: with identical inputs and
    identical fake-quantised weights, only the convolution arithmetic is left to compare.  A
    small relative difference here proves that the Q/DQ graph implements the frozen
    simulation, while the end-to-end guard can still fail because a single element crosses a
    rounding boundary and is amplified by the remaining layers.
    """
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import helper

    import gate0

    model = build_model(fused)[0]
    wrappers = gate0.install_qdq_wrappers(model, maxima)
    gate0.enable_configuration(wrappers, "q_all" if not restore_g1 else "r_only:G1")
    by_name = {wrapper.name: wrapper for wrapper in wrappers}
    # The PE layer stays floating in the deployed graphs in both arms.
    by_name[PE_CONV].enabled = False

    module_by_node = {
        row["onnx_node"]: row["pytorch_module"]
        for row in g2_common.read_json(DRAW_DIR(graph_path) / "module_map.json")["mapping"]
    }
    graph = onnx.load(str(graph_path)).graph
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"]

    probe = onnx.load(str(graph_path))
    wanted = []
    for node in conv_nodes:
        wanted.extend([node.output[0], node.input[0]])
    wanted = list(dict.fromkeys(wanted))
    for name in wanted:
        probe.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(probe.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])

    task = g2_common.read_json(CLOUD_BUNDLE / "task.json")
    member = task["members"][0]
    import zipfile

    with zipfile.ZipFile(CLOUD_BUNDLE / "assets" / "testdev.zip") as archive:
        blob = archive.read(member["image"])
    tensor, _params = g2_common.preprocess(blob)
    values = dict(zip(wanted, session.run(wanted, {"images": tensor})))

    worst_relative = 0.0
    worst_layer = None
    for node in conv_nodes:
        module_name = module_by_node[node.name]
        wrapper = by_name[module_name]
        # A restored G1 convolution keeps its original float weight and its unclipped float
        # input, exactly like the frozen local simulation.
        weight = wrapper.quantized_weight if wrapper.enabled else wrapper.original.weight
        with torch.inference_mode():
            reference = torch.nn.functional.conv2d(
                torch.from_numpy(values[node.input[0]].astype(np.float32)),
                weight,
                wrapper.original.bias,
                wrapper.original.stride,
                wrapper.original.padding,
                wrapper.original.dilation,
                wrapper.original.groups,
            ).numpy()
        difference = float(np.abs(values[node.output[0]].astype(np.float64)
                                   - reference.astype(np.float64)).max(initial=0.0))
        relative = difference / max(float(np.abs(reference).max(initial=0.0)), 1e-9)
        if relative > worst_relative:
            worst_relative = relative
            worst_layer = module_name
    return {
        "worst_relative_conv_only_difference": worst_relative,
        "worst_layer": worst_layer,
        "convolutions_compared": len(conv_nodes),
        "criterion": "same inputs and same fake-quantised weights, only the conv arithmetic compared",
        "pass": bool(worst_relative < 1e-4),
    }


def DRAW_DIR(path: Path) -> Path:
    return Path(path).parent


def preflight_onnx(model, graph_path: Path, maxima, restore_g1: bool, fused: bool = False) -> Dict[str, Any]:
    """Compare the ONNX Q/DQ output with the frozen local PyTorch Q/DQ output.

    Two references are produced.  The CPU reference isolates the *graph semantics*: ONNX
    Runtime and PyTorch on the same device must agree closely, otherwise the Q/DQ graph does
    not implement the frozen simulation.  The CUDA reference is the frozen local pipeline as it
    was actually run, and it additionally carries the GPU-versus-CPU arithmetic drift that this
    project has already documented as a standing numerical failure.
    """
    import onnxruntime as ort
    import torch

    import gate0

    def build_reference(device):
        wrapper_model = build_model(fused)[0]
        wrappers = gate0.install_qdq_wrappers(wrapper_model, maxima)
        gate0.enable_configuration(wrappers, "q_all" if not restore_g1 else "r_only:G1")
        next(wrapper for wrapper in wrappers if wrapper.name == PE_CONV).enabled = False
        wrapper_model.to(device).eval()
        return wrapper_model

    task = g2_common.read_json(CLOUD_BUNDLE / "task.json")
    member = task["members"][0]
    import zipfile

    with zipfile.ZipFile(CLOUD_BUNDLE / "assets" / "testdev.zip") as archive:
        blob = archive.read(member["image"])
    tensor, _params = g2_common.preprocess(blob)
    input_tensor = torch.from_numpy(tensor)

    references: Dict[str, np.ndarray] = {}
    for label, device in (("cpu", torch.device("cpu")), ("cuda", torch.device("cuda:0"))):
        if device.type == "cuda" and not torch.cuda.is_available():
            continue
        wrapper_model = build_reference(device)
        with torch.inference_mode():
            output = wrapper_model(input_tensor.to(device))[0].detach().cpu().numpy()
        references[label] = output

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(graph_path), sess_options=options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"images": tensor})[0]

    report: Dict[str, Any] = {
        "image_id": member["image_id"],
        "shape_reference": list(next(iter(references.values())).shape),
        "shape_comparison": list(actual.shape),
        "finite": bool(np.isfinite(actual).all()),
        "restored_g1": restore_g1,
    }
    if report["shape_reference"] != report["shape_comparison"]:
        report["status"] = "SHAPE_MISMATCH"
        return report

    def compare(reference: np.ndarray) -> Dict[str, Any]:
        entry: Dict[str, Any] = {}
        for name, section, rtol, atol in (
            ("boxes", slice(0, 4), 0.005, 0.5),
            ("scores", slice(4, 14), 0.02, 0.002),
        ):
            left = reference[:, section].astype(np.float64)
            right = actual[:, section].astype(np.float64)
            absolute = np.abs(right - left)
            tolerance = atol + rtol * np.abs(left)
            entry[name] = {
                "rtol": rtol, "atol": atol,
                "violations": int(np.count_nonzero(absolute > tolerance)),
                "max_absolute_error": float(absolute.max(initial=0.0)),
                "max_error_over_tolerance": float((absolute / tolerance).max(initial=0.0)),
                "elements_above_half_tolerance": int(np.count_nonzero(absolute > 0.5 * tolerance)),
            }
        return entry

    for label, reference in references.items():
        report[label] = compare(reference)

    cpu_pass = "cpu" not in report or (
        report["cpu"]["boxes"]["violations"] == 0 and report["cpu"]["scores"]["violations"] == 0
    )
    cuda_pass = "cuda" not in report or (
        report["cuda"]["boxes"]["violations"] == 0 and report["cuda"]["scores"]["violations"] == 0
    )
    semantics = graph_semantics_check(graph_path, maxima, restore_g1, fused)
    report["graph_semantics"] = semantics
    report["graph_semantics_match"] = bool(semantics["pass"])
    report["end_to_end_numerical_guard_pass"] = bool(cpu_pass and cuda_pass)
    report["status"] = (
        "LOCAL_QDQ_PREFLIGHT_PASS" if (cpu_pass and cuda_pass and semantics["pass"])
        else "LOCAL_QDQ_PREFLIGHT_FAILED"
    )
    report["note"] = (
        "Convolution-only and end-to-end comparisons are separate measurements. "
        "The end-to-end comparison includes rounding and other backend differences."
    )
    return report


def write_native_ort_smoke(output: Path) -> None:
    """Check all three ONNX outputs on the frozen first 12 AU-AIR frames."""
    import onnxruntime as ort

    cohort = g2_common.read_json(AU_AIR_CONTRACT.parent.parent / "cohort.json")
    sample = cohort[:12]
    require(len(sample) == 12, "The fixed AU-AIR smoke requires 12 frames")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    results = {}
    for arm in ("fp16", "int8", "int8_g1"):
        path = output / ("model_%s.onnx" % arm)
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        rows = []
        for image in sample:
            blob = Path(image["image_path"]).read_bytes()
            require(g2_common.sha256_bytes(blob) == image["sha256"], "AU-AIR sample image changed")
            tensor, _ = g2_common.preprocess(blob)
            raw = session.run(["output0"], {"images": tensor})[0]
            require(raw.shape == (1, 14, 8400) and np.isfinite(raw).all(), "Invalid native ONNX output")
            scores = raw[0, 4:]
            boxes, _ = g2_common.decode_raw(raw)
            require(float(scores.max()) > 0.001 and len(boxes) > 0, "No native ONNX candidates: " + arm)
            rows.append({
                "image_id": image["image_id"], "input_sha256": g2_common.sha256_bytes(tensor.tobytes()),
                "score_max": float(scores.max()), "nms_candidates": len(boxes),
            })
        results[arm] = {
            "onnx_sha256": g2_common.sha256_file(path),
            "score_max_min": min(row["score_max"] for row in rows),
            "score_max_max": max(row["score_max"] for row in rows),
            "total_candidates": sum(row["nms_candidates"] for row in rows), "rows": rows,
        }
    g2_common.write_json(output / "ort_smoke_12.json", {
        "status": "ORT_NONEMPTY_OUTPUT_PASS", "reference_images": len(sample), "results": results,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--unfused", action="store_true",
                        help="Build the diagnostic unfused graph (BatchNorm kept separate). "
                             "It cannot be deployed: TensorRT 8.5 refuses to build it as INT8.")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--native-export", action="store_true",
                        help="Use native Ultralytics export and the historical per-channel input/weight Q/DQ recipe")
    args = parser.parse_args()

    if args.native_export and args.unfused:
        parser.error("--native-export requires the fused detector")
    digests = verify_frozen_inputs()
    run, inputs, maxima = resolve_calibration_run(args.draw)
    default_root = "onnx_native_probe" if args.native_export else "onnx"
    output = (args.output or (STAGE / "artifacts" / default_root / ("draw%d" % args.draw))).resolve()
    output.mkdir(parents=True, exist_ok=not args.native_export)
    if args.native_export:
        os.environ["YOLO_AUTOINSTALL"] = "false"
        settings = output / ".ultralytics"
        (settings / "Ultralytics").mkdir(parents=True)
        os.environ["YOLO_CONFIG_DIR"] = str(settings)
        torch.set_num_threads(4)

    import onnx

    model, arch = build_model(not args.unfused)
    base_path = output / ("model_base_unfused.onnx" if args.unfused else "model_base_fused.onnx")
    if not base_path.is_file():
        exporter = export_native_base if args.native_export else export_base
        exporter(model, base_path)
    base_graph = onnx.load(str(base_path))
    # The reshape targets of the attention block are Shape/Gather chains after the export.
    # TensorRT cannot fold those into a layout change, and with them the head convolutions
    # receive wrongly laid out tensors and the class scores collapse to exactly zero.  The
    # graph that is known to work has constant shape tensors, so they are rewritten here.
    from g2_constantize_shapes import constantize_shapes

    shape_report = None
    if not args.native_export:
        inferred = onnx.shape_inference.infer_shapes(base_graph)
        shape_report = constantize_shapes(inferred.graph, inferred)
        base_graph = inferred
        onnx.save(base_graph, str(base_path))
        print("shape constantisation:", json.dumps(shape_report, ensure_ascii=False), flush=True)
    rows = module_map(base_graph.graph, model)
    op_counts: Dict[str, int] = {}
    for node in base_graph.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    g1_nodes = [row["onnx_node"] for row in rows if row["group"] == "G1"]
    require(len(g1_nodes) == 6, "G1 must contain exactly 6 convolutions")

    graphs: Dict[str, str] = {}
    quantized_counts: Dict[str, int] = {}
    preflights: Dict[str, Any] = {}

    fp16_path = output / "model_fp16.onnx"
    if not fp16_path.is_file():
        fp16_path.write_bytes(base_path.read_bytes())
    graphs["fp16"] = fp16_path.name

    # The module map has to exist before the preflight, which uses it to align the ONNX
    # convolution nodes with the PyTorch modules.
    g2_common.write_json(output / "module_map.json", {"mapping": rows, "g1_onnx_nodes": g1_nodes})
    g2_common.write_json(output / "activation_ranges.json", maxima)

    for name, restore in (("int8", False), ("int8_g1", True)):
        path = output / ("model_%s.onnx" % name)
        if not path.is_file():
            graph, quantized, restored = build_qdq_graph(
                base_graph, rows, maxima, restore_g1=restore, historical_recipe=args.native_export,
            )
            onnx.save(graph, str(path))
            quantized_counts[name] = len(quantized)
            require(len(quantized) == (81 if restore else 87), "Unexpected quantized conv count")
            require(len(restored) == (7 if restore else 1), "Unexpected restored conv count")
        graphs[name] = path.name
        if not args.skip_preflight:
            preflights[name] = preflight_onnx(model, path, maxima, restore, not args.unfused)

    # The two INT8 variants must carry identical frozen ranges outside G1.
    # The G1 convolutions have no Q/DQ in the int8_g1 graph, so they are excluded from the
    # comparison and the remaining 82 activation scales have to match byte for byte.
    range_digests: Dict[str, str] = {}
    range_rows: Dict[str, Dict[str, str]] = {}
    g1_modules = {row["pytorch_module"] for row in rows if row["group"] == "G1"}
    for name in ("int8", "int8_g1"):
        graph = onnx.load(str(output / graphs[name])).graph
        initializers = {tensor.name: tensor for tensor in graph.initializer}
        scales: Dict[str, str] = {}
        for node in graph.node:
            if node.op_type != "QuantizeLinear" or not node.name.endswith("_ActivationQ"):
                continue
            module = node.name[len("rampq_"): -len("_ActivationQ")].replace("_", ".")
            scales[module] = g2_common.sha256_bytes(initializers[node.input[1]].raw_data)
        range_rows[name] = scales
        shared = {k: v for k, v in scales.items() if k not in g1_modules}
        range_digests[name] = g2_common.sha256_bytes(
            "|".join("%s:%s" % (k, shared[k]) for k in sorted(shared)).encode("utf-8")
        )
        range_rows[name + "_non_g1"] = shared
    identical = (len(range_rows["int8_non_g1"]) == len(range_rows["int8_g1_non_g1"])
                 and len(range_rows["int8_non_g1"]) > 0
                 and range_digests["int8"] == range_digests["int8_g1"])

    manifest = {
        "schema": "rampq.gate2.onnx_bundle/v1",
        "draw": args.draw,
        "calibration_run": run.name,
        "calibration_seed": inputs.get("seed"),
        "calibration_sampling": inputs.get("sampling"),
        "calibration_sizes": inputs.get("calibration_sizes"),
        "frozen_inputs": digests,
        "recipe": ("native_ultralytics_per_channel_conv_qdq_pe_float" if args.native_export else "legacy"),
        "shape_constantisation": shape_report,
        "base_graph": {
            "file": base_path.name,
            "sha256": g2_common.sha256_file(base_path),
            "batch_norm_folded": not args.unfused,
            "op_counts": op_counts,
        },
        "module_map": rows,
        "g1_onnx_nodes": g1_nodes,
        "graphs": {name: {"file": graphs[name], "sha256": g2_common.sha256_file(output / graphs[name])}
                   for name in graphs},
        "quantized_conv_counts": quantized_counts or {"int8": 87, "int8_g1": 81},
        "activation_scale_digest": range_digests,
        "activation_scales_identical_outside_g1": identical,
        "activation_scale_rows": range_rows,
        "g1_modules_without_qdq": sorted(g1_modules),
        "local_qdq_preflight": preflights,
        "script_sha256": g2_common.sha256_file(Path(__file__)),
        "shared_core_sha256": g2_common.sha256_file(STAGE / "scripts" / "g2_common.py"),
    }
    g2_common.write_json(output / "manifest.json", manifest)
    if args.native_export:
        write_native_ort_smoke(output)
    print(json.dumps({
        "draw": args.draw,
        "calibration_run": run.name,
        "output": str(output),
        "graphs": {k: v["sha256"] for k, v in manifest["graphs"].items()},
        "activation_scales_identical_outside_g1": manifest["activation_scales_identical_outside_g1"],
        "preflight_status": {k: v.get("status") for k, v in preflights.items()},
        "preflight_max_error": {
            arm: {
                device: {part: report[device][part]["max_absolute_error"] for part in ("boxes", "scores")}
                for device in ("cpu", "cuda") if device in report
            } for arm, report in preflights.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
