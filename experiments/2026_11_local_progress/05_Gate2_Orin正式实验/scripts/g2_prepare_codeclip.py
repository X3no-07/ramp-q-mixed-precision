"""Prepare the historical code-Clip import control on the current checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort

import g2_build_onnx as export
import g2_common as common
from g2_package import build_spec, engine_configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = export.STAGE / "artifacts"
    source = root / "onnx_native_probe" / ("draw%d" % args.draw)
    output = root / "onnx_codeclip_probe" / source.name
    output.mkdir(parents=True, exist_ok=False)
    historical_scripts = export.PROJECT / "02_Gate05_Orin部署验证" / "scripts"
    sys.path.insert(0, str(historical_scripts))
    from prepare_gate05_matched_control_family import rewrite

    manifest = common.read_json(source / "manifest.json")
    export.require(manifest["recipe"] == "native_ultralytics_per_channel_conv_qdq_pe_float",
                   "The code-Clip control needs the native-export source")
    module_map = common.read_json(source / "module_map.json")
    ranges = common.read_json(source / "activation_ranges.json")
    for row in module_map["mapping"]:
        row["activation_scale"] = float(np.float32(max(ranges[row["pytorch_module"]] / 127, 1e-12)))
    common.write_json(output / "module_map.json", module_map)
    shutil.copyfile(source / "activation_ranges.json", output / "activation_ranges.json")
    reference = common.read_json(source / "ort_smoke_12.json")
    cohort = common.read_json(export.AU_AIR_CONTRACT.parent.parent / "cohort.json")
    samples = []
    for row, check in zip(cohort[:12], reference["results"]["fp16"]["rows"], strict=True):
        blob = Path(row["image_path"]).read_bytes()
        tensor, _ = common.preprocess(blob)
        export.require(row["image_id"] == check["image_id"] and common.sha256_bytes(blob) == row["sha256"]
                       and common.sha256_bytes(tensor.tobytes()) == check["input_sha256"], "Sample has changed")
        samples.append((row["image_id"], tensor))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    checks = {}
    fp16 = source / "model_fp16.onnx"
    shutil.copyfile(fp16, output / fp16.name)
    for config in engine_configs([args.draw]):
        name = config["kind"]
        if name == "fp16":
            continue
        parent = source / ("model_%s.onnx" % name)
        parent_sha = common.sha256_file(parent)
        export.require(parent_sha == manifest["graphs"][name]["sha256"], "Native source graph changed: " + name)
        spec = build_spec(config, module_map)
        for row in spec["requests"]:
            row["original_activation_input"] = row["activation_input"]
        graph, audit = rewrite(onnx.load(parent), spec, module_map, spec["quantized_conv_count"])
        path = output / parent.name
        onnx.save(graph, path)
        common.write_json(output / ("rewrite_%s.json" % name), audit)
        parent_session = ort.InferenceSession(str(parent), sess_options=options, providers=["CPUExecutionProvider"])
        changed_session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        rows = []
        for image_id, tensor in samples:
            left = parent_session.run(["output0"], {"images": tensor})[0]
            right = changed_session.run(["output0"], {"images": tensor})[0]
            export.require(np.isfinite(left).all() and np.isfinite(right).all(), "Nonfinite code-Clip output")
            rows.append({"image_id": image_id, "bitwise_equal": left.tobytes() == right.tobytes(),
                         "max_abs_difference": float(np.max(np.abs(left - right)))})
        checks[name] = {"parent_sha256": parent_sha, "codeclip_onnx_sha256": common.sha256_file(path),
                        "clip_count": len(audit["clip_names"]), "clip_names": audit["clip_names"], "rows": rows}
        print(name, len(audit["clip_names"]), "code Clip nodes,", sum(row["bitwise_equal"] for row in rows),
              "bitwise-equal outputs out of", len(rows), flush=True)
    passed = all(row["bitwise_equal"] for check in checks.values() for row in check["rows"])
    common.write_json(output / "ort_equivalence.json", {
        "status": "ORT_BITWISE_MATCH" if passed else "ORT_DIFFERENCE",
        "source_manifest_sha256": common.sha256_file(source / "manifest.json"), "variants": checks,
        "requires_board_parser_bound_correction": [-127, 127],
    })
    export.require(passed, "Code-Clip rewrite changed the sampled ORT outputs")


if __name__ == "__main__":
    main()
