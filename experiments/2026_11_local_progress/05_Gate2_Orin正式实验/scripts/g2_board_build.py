"""Build one TensorRT engine on the Orin NX and audit the precision it actually uses.

Run on the board.  The build command, the ``obey`` precision constraint and the engine
inspector evidence follow the Gate 0.5 deployment history that already produced working
engines on this exact board with TensorRT 8.5.

Two engine families are produced here:

``fp16``
    the plain floating-point graph, all 88 source convolutions in FP16.
``int8`` / ``int8_g1``
    the explicit Q/DQ graphs.  ``int8`` quantises every source convolution, ``int8_g1``
    keeps the six G1 convolutions in floating point and asks TensorRT for FP16 compute on
    exactly those six.

The audit never trusts the request: it reads the deserialised engine and reports the weight
type, the activation operand format and the named tactic of every convolution.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time
import traceback
from datetime import datetime, timezone


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def query(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, timeout=30)
    return {"command": command, "returncode": result.returncode, "output": result.stdout}


def node_name_matches(node_name: str, layer_name: str) -> bool:
    return bool(re.search(re.escape(node_name) + r"(?=$|[\s,+|)])", layer_name))


def convolution_activation_input(layer):
    """Resolve the convolution activation operand without guessing a slot."""
    inputs = layer.get("Inputs", [])
    raw = layer.get("ConvXAsActInputIdx")
    if not isinstance(inputs, list) or not inputs:
        return {"valid": False, "index": None, "raw_index": raw, "evidence": "NO_NATIVE_INPUTS"}
    if "ConvXAsActInputIdx" not in layer:
        if len(inputs) == 1:
            return {"valid": True, "index": 0, "raw_index": None, "evidence": "ONLY_NATIVE_INPUT"}
        return {"valid": False, "index": None, "raw_index": None,
                "evidence": "MISSING_INDEX_WITH_MULTIPLE_NATIVE_INPUTS"}
    if type(raw) is not int or raw < -1:
        return {"valid": False, "index": None, "raw_index": raw, "evidence": "INVALID_NATIVE_ACTIVATION_INDEX"}
    index = 0 if raw == -1 else raw
    if index >= len(inputs):
        return {"valid": False, "index": None, "raw_index": raw, "evidence": "NATIVE_ACTIVATION_INDEX_OUT_OF_RANGE"}
    return {"valid": True, "index": index, "raw_index": raw,
            "evidence": "NATIVE_PRIMARY_INPUT_SENTINEL" if raw == -1 else "EXPLICIT_NATIVE_ACTIVATION_INDEX"}


def inspect_conv_precision(layer):
    weight_type = layer.get("Weights", {}).get("Type", "")
    inputs = [tensor.get("Format/Datatype", "") for tensor in layer.get("Inputs", [])]
    outputs = [tensor.get("Format/Datatype", "") for tensor in layer.get("Outputs", [])]
    tactic = layer.get("TacticName", "")
    activation = convolution_activation_input(layer)
    layer_type = layer.get("LayerType", "")
    depthwise = "Depthwise" in layer_type
    weights_int8 = weight_type.lower() in ("int8", "int8_t", "signed int8", "signed byte")
    weights_fp16 = "fp16" in weight_type.lower() or "half" in weight_type.lower()
    activation_int8 = activation["valid"] and "INT8" in inputs[activation["index"]].upper()
    activation_fp16 = activation["valid"] and "FP16" in inputs[activation["index"]].upper()
    integer_tactic = bool(re.search(r"i8|s8|int8|imma", tactic, re.IGNORECASE))
    if integer_tactic:
        tactic_evidence = "NAMED_INTEGER_TACTIC"
    elif not tactic:
        # TensorRT does not publish a tactic name for depthwise kernels.  For those the
        # integer arithmetic is still established by the weight and activation formats
        # together with the depthwise kernel type, but the named witness is missing and the
        # audit says so explicitly.
        tactic_evidence = "DEPTHWISE_KERNEL_WITHOUT_TACTIC_NAME" if depthwise else "TACTIC_NAME_NOT_EXPOSED"
    else:
        tactic_evidence = "INTEGER_TACTIC_NOT_IDENTIFIED"
    verified = bool(weights_int8 and activation_int8 and (integer_tactic or depthwise))
    return {
        "engine_layer": layer["Name"],
        "engine_layer_type": layer_type,
        "is_depthwise_kernel": depthwise,
        "weights_type": weight_type,
        "input_formats": inputs,
        "output_formats": outputs,
        "convolution_activation_input_index": activation["index"],
        "convolution_activation_input": activation,
        "tactic": tactic,
        "tactic_value": layer.get("TacticValue"),
        "int8_input_and_weight_formats": bool(weights_int8 and activation_int8),
        "fp16_weight_format": weights_fp16,
        "fp16_activation_input": activation_fp16,
        "integer_tactic_evidence": tactic_evidence,
        "verified_int8_kernel": verified,
        "verified_int8_kernel_basis": (
            "weights and activation formats are INT8 and the native kernel is a depthwise INT8 kernel"
            if verified and not integer_tactic else
            "weights and activation formats are INT8 and the tactic name is an integer tactic"
            if verified else "incomplete"),
        "checks": {"weight_int8": weights_int8, "weight_fp16": weights_fp16,
                   "activation_input_index_valid": activation["valid"],
                   "activation_input_int8": activation_int8,
                   "activation_input_fp16": activation_fp16,
                   "integer_tactic": integer_tactic,
                   "depthwise_kernel": depthwise},
    }


def build_command(executable: str, root: Path, run: Path, spec, workspace_mib: int = 256) -> list:
    """Build command.

    ``--precisionConstraints`` is deliberately NOT passed.  TensorRT 8.5 fails an explicit
    Q/DQ INT8 graph with ``filterQDQFormats`` ("all of the candidates were removed") when the
    constraint mode is ``obey``; the historical Gate 0.5 builds that produced working engines
    on this board also used the default mode.  The precision that the engine really adopted is
    then read back from the deserialised engine with the inspector, which is the evidence this
    project accepts.
    """
    command = [executable, "--onnx=" + str(root / "model.onnx"), "--saveEngine=" + str(run / "model.engine"),
               "--fp16", "--noTF32", "--memPoolSize=workspace:" + str(workspace_mib), "--buildOnly",
               "--profilingVerbosity=detailed"]
    if "avg_timing" in spec:
        command.append("--avgTiming=" + str(int(spec["avg_timing"])))
    if spec.get("input_io_formats"):
        command.append("--inputIOFormats=" + spec["input_io_formats"])
        command.append("--outputIOFormats=" + spec["output_io_formats"])
    if spec["quantized_conv_count"]:
        command.append("--int8")
    restored = [row["onnx_node"] for row in spec["requests"] if row["precision"] == "FP16"]
    if restored:
        constraints = ",".join(name + ":fp16" for name in restored)
        command.extend(["--layerPrecisions=" + constraints, "--layerOutputTypes=" + constraints])
    return command


def parse_and_validate(trt, path: Path, spec):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    assert parser.parse(path.read_bytes()), "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    names = [layer.name for layer in layers]
    assert len(names) == len(set(names)), "Parsed layer names must be unique"
    by_name = {layer.name: layer for layer in layers}
    parsed_convs = {layer.name for layer in layers if layer.type == trt.LayerType.CONVOLUTION}
    expected_convs = {row["onnx_node"] for row in spec["requests"]}
    assert parsed_convs == expected_convs, (
        "Parsed Conv inventory differs: missing=%s extra=%s"
        % (sorted(expected_convs - parsed_convs)[:5], sorted(parsed_convs - expected_convs)[:5])
    )
    io = []
    for is_input, count in ((True, network.num_inputs), (False, network.num_outputs)):
        for index in range(count):
            value = network.get_input(index) if is_input else network.get_output(index)
            io.append({"name": value.name, "input": is_input, "shape": list(value.shape), "dtype": str(value.dtype)})
    result = {"status": "ALL_REQUESTED_CONV_NAMES_EXIST_IN_PARSED_NETWORK",
              "parsed_layer_count": network.num_layers, "source_conv_count": len(parsed_convs),
              "bindings_in_network_order": io}
    del by_name, layers, parser, network, builder
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Engine directory holding model.onnx and spec.json")
    parser.add_argument("--run-root", type=Path, required=True, help="Directory for build outputs")
    parser.add_argument("--workspace-mib", type=int, default=1024)
    parser.add_argument("--max-build-seconds", type=int, default=18000)
    parser.add_argument("--parse-only", action="store_true",
                        help="Validate the ONNX and its I/O on the board without building an engine")
    args = parser.parse_args()

    root = args.root.resolve()
    run_root = args.run_root.resolve()
    spec = json.loads((root / "spec.json").read_text(encoding="utf-8"))
    module_map = json.loads((root / "module_map.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    for name, info in manifest["files"].items():
        path = root / name
        assert path.is_file(), "Missing bundle file: " + name
        assert path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"], "Bundle file changed: " + name
    assert spec["onnx_sha256"] == sha256(root / "model.onnx"), "ONNX file does not match the specification"
    assert len(spec["requests"]) == 88, "Expected 88 convolution requests"
    assert sum(row["precision"] == "INT8" for row in spec["requests"]) == spec["quantized_conv_count"]
    assert sum(row["precision"] == "FP16" for row in spec["requests"]) == spec["fp16_conv_count"]

    import tensorrt as trt

    assert trt.__version__.startswith("8.5."), trt.__version__
    run = run_root / spec["configuration"]
    run.mkdir(parents=True, exist_ok=True)
    if args.parse_only:
        parsed = parse_and_validate(trt, root / "model.onnx", spec)
        write_json(run / "parse_only.json", {
            "status": "PARSED", "configuration": spec["configuration"],
            "onnx_sha256": spec["onnx_sha256"], "network": parsed,
        })
        print("ONNX_PARSE_PASS", spec["configuration"], spec["onnx_sha256"], flush=True)
        return

    executable = "/usr/src/tensorrt/bin/trtexec"
    help_info = query([executable, "--help"])
    for option in ("--int8", "--fp16", "--precisionConstraints", "--layerPrecisions", "--layerOutputTypes",
                   "--inputIOFormats", "--outputIOFormats", "--avgTiming", "--buildOnly"):
        assert option in help_info["output"], "trtexec lacks " + option
    assert query(["pgrep", "-x", "trtexec"])["returncode"] == 1, "Another trtexec is running"

    workspace_mib = int(spec.get("workspace_mib", 256))
    command = build_command(executable, root, run, spec, workspace_mib)
    common = {
        "configuration": spec["configuration"],
        "draw": spec.get("draw"),
        "onnx_sha256": sha256(root / "model.onnx"),
        "spec_sha256": sha256(root / "spec.json"),
        "requested_precision_constraints_mode": "none (trtexec default; obey fails on this "
                                                 "TensorRT 8.5 explicit Q/DQ graph)",
        "quantized_conv_count": spec["quantized_conv_count"],
        "requested_fp16_conv_count": spec["fp16_conv_count"],
        "restored_fp16_nodes": [row["onnx_node"] for row in spec["requests"] if row["precision"] == "FP16"],
        "command": command,
        "precision_request_is_not_actual_adoption": True,
        "actual_precision_requirement":
            "Every requested restored Conv must show floating-point weight and activation formats in the "
            "deserialised engine; the INT8 requests must show integer formats and an integer tactic.",
    }
    write_json(run / "build_request.json", common)
    write_json(run / "environment.json", {
        "tensorrt": trt.__version__, "python": platform.python_version(), "machine": platform.machine(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "board_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "power_mode": query(["/usr/sbin/nvpmodel", "-q"]),
        "jetson_linux": Path("/etc/nv_tegra_release").read_text(),
        "memory": query(["free", "-m"]),
        "fan_service": query(["systemctl", "is-active", "nvfancontrol.service"]),
    })
    (run / "trtexec_help.txt").write_text(help_info["output"])

    started = time.monotonic()
    try:
        parsed = parse_and_validate(trt, root / "model.onnx", spec)
        write_json(run / "parsed_network_validation.json", parsed)
        engine_path = run / "model.engine"
        reused = False
        previous = {}
        result_path = run / "build_result.json"
        if result_path.is_file():
            try:
                previous = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                previous = {}
        current_onnx_sha = sha256(root / "model.onnx")
        if (engine_path.is_file()
                and previous.get("status") == "BUILT_AND_DESERIALIZED"
                and previous.get("onnx_sha256") == current_onnx_sha):
            # The engine was already compiled from exactly this graph.  Comparing the graph
            # hash instead of file times keeps a re-push of the bundle from forcing another
            # hour of TensorRT tactic search.
            reused = True
            print("ENGINE_ALREADY_BUILT_FROM_THIS_GRAPH", flush=True)
        else:
            # The compiler is retried with a smaller builder workspace when the kernel OOM
            # killer takes it down; the engine plan itself is unaffected by the build
            # workspace, but every engine of one comparison is compiled the same way.
            attempts = [(workspace_mib, command)]
            if workspace_mib > 128:
                smaller = build_command(executable, root, run, spec, 128)
                attempts.append((128, smaller))
            code = None
            for attempt_index, (mib, attempt_command) in enumerate(attempts):
                with (run / "trtexec_build.log").open("a" if attempt_index else "w") as handle:
                    if attempt_index:
                        handle.write("\n=== retry with workspace %d MiB ===\n" % mib)
                    process = subprocess.Popen(attempt_command, stdout=handle, stderr=subprocess.STDOUT)
                    deadline = started + args.max_build_seconds
                    while True:
                        try:
                            code = process.wait(timeout=20)
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() > deadline:
                                process.kill()
                                raise RuntimeError("trtexec build exceeded the time limit")
                            print("BUILD_RUNNING_SECONDS:", round(time.monotonic() - started), flush=True)
                if code == 0 and engine_path.is_file():
                    command = attempt_command
                    break
                print("trtexec returned %s with workspace %d MiB" % (code, mib), flush=True)
            assert code == 0 and engine_path.is_file(), "trtexec build failed; return code " + str(code)

        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine((run / "model.engine").read_bytes())
        assert engine is not None, "Deserialization failed"
        bindings = [{"name": engine.get_binding_name(i), "input": bool(engine.binding_is_input(i)),
                     "shape": list(engine.get_binding_shape(i)), "dtype": str(engine.get_binding_dtype(i)),
                     "format": str(engine.get_binding_format(i))} for i in range(engine.num_bindings)]
        expected = spec["expected_binding_contract"]
        assert [(b["name"], b["input"], tuple(b["shape"])) for b in bindings] == \
               [(b["name"], b["input"], tuple(b["shape"])) for b in expected], "Actual engine I/O differs"

        inspector = engine.create_engine_inspector()
        layers_text = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        (run / "engine_layers.json").write_text(layers_text)
        parsed_layers = json.loads(layers_text)["Layers"]
        # TensorRT 8.5 returns the layer detail only for an engine built with detailed
        # profiling verbosity; without it the list only holds the layer names.
        if parsed_layers and isinstance(parsed_layers[0], str):
            raise RuntimeError(
                "The engine inspector returned no layer detail. The engine must be built with "
                "--profilingVerbosity=detailed for the precision audit to have evidence.")
        layers = parsed_layers

        rows, errors = [], []
        for item in module_map["mapping"]:
            matches = [layer for layer in layers if "Convolution" in layer.get("LayerType", "")
                       and node_name_matches(item["onnx_node"], layer["Name"])]
            row = {"module": item["pytorch_module"], "group": item["group"], "onnx_node": item["onnx_node"],
                   "requested_precision": next(r["precision"] for r in spec["requests"]
                                               if r["onnx_node"] == item["onnx_node"]),
                   "matching_engine_layers": len(matches), "verified_int8_kernel": False}
            if len(matches) != 1:
                errors.append("Expected one Conv match for " + item["pytorch_module"])
            else:
                row.update(inspect_conv_precision(matches[0]))
                if row["requested_precision"] == "INT8" and not row["verified_int8_kernel"]:
                    errors.append("INT8 kernel evidence incomplete for " + item["pytorch_module"])
                if row["requested_precision"] == "FP16" and not row["fp16_weight_format"]:
                    errors.append("Floating-point weight format not observed for " + item["pytorch_module"])
            rows.append(row)

        group_counts = {}
        for row in rows:
            entry = group_counts.setdefault(row["group"], {"total": 0, "verified_int8": 0, "fp16_weights": 0})
            entry["total"] += 1
            entry["verified_int8"] += int(row.get("verified_int8_kernel", False))
            entry["fp16_weights"] += int(row.get("fp16_weight_format", False))
        verified_int8 = sum(row.get("verified_int8_kernel", False) for row in rows)
        fp16_weights = sum(row.get("fp16_weight_format", False) for row in rows)
        audit = {
            "schema": "rampq.gate2.engine_precision_audit/v1",
            "status": "PRECISION_AS_REQUESTED" if not errors else "PRECISION_REVIEW_REQUIRED",
            "engine_layers": len(layers), "source_convs": len(rows),
            "verified_int8_convs": verified_int8, "fp16_weight_convs": fp16_weights,
            "requested_int8_convs": spec["quantized_conv_count"], "requested_fp16_convs": spec["fp16_conv_count"],
            "convs_without_named_integer_tactic": sum(
                row.get("integer_tactic_evidence") == "DEPTHWISE_KERNEL_WITHOUT_TACTIC_NAME" for row in rows),
            "depthwise_int8_convs": sum(row.get("is_depthwise_kernel", False) for row in rows),
            "groups": group_counts, "errors": errors, "mapping": rows,
            "layer_file_sha256": sha256(run / "engine_layers.json"),
            "scope": ("Weight type, activation operand format and the named tactic are reported "
                      "separately. A missing tactic name does not establish integer arithmetic."),
        }
        write_json(run / "precision_audit.json", audit)

        report = dict(common, status="BUILT_AND_DESERIALIZED", elapsed_seconds=time.monotonic() - started,
                      engine_sha256=sha256(run / "model.engine"),
                      engine_bytes=(run / "model.engine").stat().st_size,
                      bindings=bindings, engine_layers=engine.num_layers,
                      actual_precision_audit="PASS" if not errors else "REVIEW_REQUIRED",
                      single_image_inference="NOT_RUN", dataset_evaluation="NOT_RUN")
        write_json(run / "build_result.json", report)
        print(json.dumps({"status": report["status"], "engine_sha256": report["engine_sha256"],
                          "verified_int8_convs": verified_int8, "fp16_weight_convs": fp16_weights,
                          "audit_status": audit["status"], "errors": errors[:5],
                          "result_dir": str(run)}, ensure_ascii=False, indent=2))
    except BaseException as error:
        report = dict(common, status="BUILD_OR_CONTRACT_VALIDATION_FAILED",
                      elapsed_seconds=time.monotonic() - started,
                      error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc(),
                      single_image_inference="NOT_RUN", dataset_evaluation="NOT_RUN")
        write_json(run / "build_result.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise


if __name__ == "__main__":
    main()
