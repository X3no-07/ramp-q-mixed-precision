"""Assemble the board bundle: engine graphs, build specifications, scripts and the image list.

One bundle is produced per calibration draw plus one shared FP16 bundle.  Every engine
directory carries its own ``model.onnx``, ``spec.json``, ``module_map.json`` and
``manifest.json`` so the board can verify the exact bytes it is about to compile.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Dict, List

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE / "scripts"))
import g2_common  # noqa: E402

ONNX_ROOT = STAGE / "artifacts" / "onnx_fused"
SCRIPT_ROOT = STAGE / "scripts"
BOARD_SCRIPTS = ("g2_common.py", "g2_board_engine.py", "g2_board_build.py", "g2_board_run.py",
                 "g2_board_latency.py")
# TensorRT 8.5 cannot implement this convolution as INT8 in the explicit Q/DQ graph, so it
# stays in floating point in every configuration.  It is 1x1 on a 20x20 map, about 0.03% of the
# 6.4 GFLOP network.
PE_CONV = "model.10.m.0.attn.pe.conv"
BINDING_CONTRACT = [
    {"name": "images", "input": True, "shape": [1, 3, 640, 640], "dtype": "DataType.FLOAT"},
    {"name": "output0", "input": False, "shape": [1, 14, 8400], "dtype": "DataType.FLOAT"},
]


def engine_configs(draws: List[int]) -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = [
        {"name": "fp16", "draw": None, "graph": "fp16", "kind": "fp16"},
    ]
    for draw in draws:
        configs.append({"name": "int8_d%d" % draw, "draw": draw, "graph": "int8", "kind": "int8"})
        configs.append({"name": "int8_g1_d%d" % draw, "draw": draw, "graph": "int8_g1", "kind": "int8_g1"})
    return configs


def build_spec(config: Dict[str, Any], module_map: Dict[str, Any]) -> Dict[str, Any]:
    requests = []
    for row in module_map["mapping"]:
        if config["kind"] == "fp16":
            precision = "FP16"
        elif row["pytorch_module"] == PE_CONV:
            precision = "FP16"
        elif config["kind"] == "int8":
            precision = "INT8"
        else:
            precision = "FP16" if row["group"] == "G1" else "INT8"
        requests.append({
            "module": row["pytorch_module"], "onnx_node": row["onnx_node"], "group": row["group"],
            "precision": precision, "weight_input": row["weight_input"],
            "activation_input": row["activation_input"],
        })
    return {
        "schema": "rampq.gate2.engine_build_spec/v1",
        "configuration": config["name"],
        "draw": config["draw"],
        "kind": config["kind"],
        "precisionConstraints": "none",
        "precision_constraints_note": (
            "trtexec's default mode. TensorRT 8.5 fails an explicit Q/DQ INT8 graph with "
            "filterQDQFormats when the mode is 'obey', and the historical Gate 0.5 builds that "
            "produced working engines on this board also used the default. The precision the "
            "engine really adopted is read back from the deserialised engine."
        ),
        "quantized_conv_count": sum(r["precision"] == "INT8" for r in requests),
        "fp16_conv_count": sum(r["precision"] == "FP16" for r in requests),
        "requests": requests,
        "expected_binding_contract": BINDING_CONTRACT,
        "primary_output_name": "output0",
        "workspace_mib": 256,
        "input_io_formats": "fp32:chw",
        "output_io_formats": "fp32:chw",
        "workspace_mib": 1024,
        "avg_timing": 1,
        "max_build_seconds": 3600,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "board_bundle")
    parser.add_argument("--cohort", type=Path, required=True, help="AU-AIR cohort.json")
    parser.add_argument("--image-root", type=Path, required=True, help="Directory holding the JPEG files")
    parser.add_argument("--limit", type=int, default=0, help="0 means the whole cohort")
    parser.add_argument("--copy-images", action="store_true",
                        help="Copy the JPEG files into the bundle instead of referencing them")
    parser.add_argument("--onnx-root", type=Path, default=ONNX_ROOT,
                        help="Directory holding the per-draw engine graphs")
    args = parser.parse_args()

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for name in BOARD_SCRIPTS:
        shutil.copy2(SCRIPT_ROOT / name, output / name)

    module_maps: Dict[int, Dict[str, Any]] = {}
    manifests: Dict[int, Dict[str, Any]] = {}
    available_draws = []
    for draw in args.draws:
        draw_dir = args.onnx_root / ("draw%d" % draw)
        if not (draw_dir / "module_map.json").is_file():
            # A draw whose engine graph has not been prepared yet is left out of the bundle
            # instead of failing the whole packaging step.  The build stage only asks for the
            # draws that are present.
            print("SKIP draw %d: %s has no engine graph yet" % (draw, draw_dir))
            continue
        module_maps[draw] = g2_common.read_json(draw_dir / "module_map.json")
        manifests[draw] = g2_common.read_json(draw_dir / "manifest.json")
        available_draws.append(draw)
    if not available_draws:
        raise RuntimeError("No calibration draw has an engine graph yet under %s" % args.onnx_root)
    args.draws = available_draws

    fp16_map = module_maps[args.draws[0]]
    engine_root = output / "engines"
    engine_root.mkdir(parents=True, exist_ok=True)
    written = []
    for config in engine_configs(args.draws):
        directory = engine_root / config["name"]
        directory.mkdir(parents=True, exist_ok=True)
        source_draw = config["draw"] or args.draws[0]
        draw_dir = args.onnx_root / ("draw%d" % source_draw)
        graph_name = config["graph"] if config["draw"] else "fp16"
        source_onnx = draw_dir / ("model_%s.onnx" % graph_name)
        target_onnx = directory / "model.onnx"
        shutil.copy2(source_onnx, target_onnx)
        module_map = module_maps[source_draw]
        g2_common.write_json(directory / "module_map.json", module_map)
        spec = build_spec(config, module_map)
        spec["onnx_sha256"] = g2_common.sha256_file(target_onnx)
        spec["source_manifest_sha256"] = g2_common.sha256_file(draw_dir / "manifest.json")
        spec["calibration_run"] = manifests[source_draw]["calibration_run"]
        spec["calibration_seed"] = manifests[source_draw]["calibration_seed"]
        g2_common.write_json(directory / "spec.json", spec)
        files = {
            "model.onnx": {"sha256": g2_common.sha256_file(target_onnx),
                           "bytes": target_onnx.stat().st_size},
            "spec.json": {"sha256": g2_common.sha256_file(directory / "spec.json"),
                          "bytes": (directory / "spec.json").stat().st_size},
            "module_map.json": {"sha256": g2_common.sha256_file(directory / "module_map.json"),
                                "bytes": (directory / "module_map.json").stat().st_size},
        }
        g2_common.write_json(directory / "manifest.json", {"schema": "rampq.gate2.engine_files/v1",
                                                           "files": files})
        written.append({"configuration": config["name"], "draw": config["draw"], "kind": config["kind"],
                        "onnx_sha256": spec["onnx_sha256"],
                        "quantized_conv_count": spec["quantized_conv_count"],
                        "fp16_conv_count": spec["fp16_conv_count"]})

    cohort = g2_common.read_json(args.cohort)
    if args.limit:
        cohort = cohort[: args.limit]
    images_dir = output / "images"
    if args.copy_images:
        images_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in cohort:
        source = Path(row["image_path"])
        if not source.is_file():
            candidate = args.image_root / source.name
            if candidate.is_file():
                source = candidate
            else:
                raise FileNotFoundError("Missing cohort image: " + str(row["image_path"]))
        if args.copy_images:
            target = images_dir / source.name
            if not target.is_file():
                shutil.copy2(source, target)
            # The board unpacks the bundle into its own working directory, so the image
            # list has to carry the board-relative path, not the Windows one.
            board_path = "images/" + source.name
        else:
            board_path = source
        lines.append(json.dumps({"image_id": row["image_id"], "sha256": row["sha256"],
                                 "path": str(board_path).replace("\\", "/"),
                                 "width": row["width"], "height": row["height"]},
                                ensure_ascii=False))
    list_path = output / "image_list.jsonl"
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bundle_manifest = {
        "schema": "rampq.gate2.board_bundle/v1",
        "engines": written,
        "image_count": len(cohort),
        "image_list_sha256": g2_common.sha256_file(list_path),
        "scripts": {name: g2_common.sha256_file(output / name) for name in BOARD_SCRIPTS},
        "binding_contract": BINDING_CONTRACT,
    }
    g2_common.write_json(output / "bundle_manifest.json", bundle_manifest)
    print(json.dumps({"output": str(output), "engines": [w["configuration"] for w in written],
                      "image_count": len(cohort), "image_list_sha256": bundle_manifest["image_list_sha256"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
