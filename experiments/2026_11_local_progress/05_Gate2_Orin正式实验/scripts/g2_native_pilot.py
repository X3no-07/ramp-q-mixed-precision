"""Test the native-export candidate on the 12 fixed images in an isolated board directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys
import tarfile
import time

import g2_run as legacy


SCRIPTS = Path(__file__).resolve().parent
NATIVE_ROOT = legacy.ARTIFACTS / "onnx_native_probe"
CONFIGS = ("int8_d1", "int8_g1_d1", "fp16")
GRAPH_NAMES = {"int8_d1": "int8", "int8_g1_d1": "int8_g1", "fp16": "fp16"}
TOOL_NAMES = ("g2_package.py", "g2_board_build.py", "g2_board_dump_raw.py",
              "g2_board_engine.py", "g2_board_run.py", "g2_common.py", "g2_verify_engines.py")
SAMPLE_COUNT = 12


def read(path):
    return json.loads(path.read_bytes())


def require(ok, explanation):
    if not ok:
        raise RuntimeError(explanation)


def python(script, *args):
    result = legacy.run([sys.executable, "-X", "utf8", "-B", "-u", str(SCRIPTS / script), *map(str, args)])
    require(result.returncode == 0, script + " failed")


def prepare():
    import hashlib

    draw = NATIVE_ROOT / "draw1"
    manifest = read(draw / "manifest.json")
    preflight = read(draw / "ort_smoke_12.json")
    require(manifest["recipe"] == "native_ultralytics_per_channel_conv_qdq_pe_float"
            and manifest["activation_scales_identical_outside_g1"], "Unexpected native Q/DQ recipe")
    require(preflight["status"] == "ORT_NONEMPTY_OUTPUT_PASS"
            and preflight["reference_images"] == SAMPLE_COUNT, "Native ONNX Runtime smoke is missing")
    hashes = {}
    for config, name in GRAPH_NAMES.items():
        graph = manifest["graphs"][name]
        digest = legacy.sha256_file(draw / graph["file"])
        require(digest == graph["sha256"] == preflight["results"][name]["onnx_sha256"],
                "ONNX graph differs from the checked candidate: " + config)
        hashes[config] = digest
    input_identity = dict(graphs=hashes, sample=legacy.sha256_file(draw / "ort_smoke_12.json"),
                          tools={name: legacy.sha256_file(SCRIPTS / name) for name in TOOL_NAMES})
    identity = hashlib.sha256(json.dumps(input_identity, sort_keys=True).encode()).hexdigest()
    local = legacy.ARTIFACTS / "native_pilot" / identity[:16]
    remote = "/home/nvidia/rampq/gate2_native/" + identity[:16]
    archive = local / "bundle.tar.gz"
    bundle = local / "bundle"
    local.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        python("g2_package.py", "--draws", 1, "--output", bundle, "--cohort", legacy.COHORT,
               "--image-root", legacy.IMAGE_ROOT, "--limit", SAMPLE_COUNT, "--copy-images", "--onnx-root", NATIVE_ROOT)
        shutil.copyfile(SCRIPTS / "g2_board_dump_raw.py", bundle / "g2_board_dump_raw.py")
        records = [json.loads(line) for line in (bundle / "image_list.jsonl").read_text(encoding="utf-8").splitlines()]
        require([row["image_id"] for row in records] ==
                [row["image_id"] for row in preflight["results"]["fp16"]["rows"]], "Board image list differs from ORT smoke")
        temporary = local / "bundle.tar.gz.tmp"
        with tarfile.open(temporary, "w:gz") as tar:
            for item in sorted(bundle.iterdir()):
                tar.add(item, arcname=item.name)
        temporary.replace(archive)
        (local / "contract.json").write_text(json.dumps(input_identity, indent=2), encoding="utf-8")
    print("Native candidate:", local, flush=True)
    return local, remote, hashes


def remote_run(command, *, timeout=120):
    result = legacy.ssh(command, timeout=timeout, attempts=1)
    require(result.returncode == 0, "Board command failed")
    return result.stdout


def stage_board(local, remote, hashes):
    archive = local / "bundle.tar.gz"
    digest = legacy.sha256_file(archive)
    remote_run("mkdir -p " + remote)
    exists = legacy.ssh("cd " + remote + " && test -f .bundle_" + digest, attempts=1, timeout=35)
    if exists.returncode != 0:
        result = legacy.scp(str(archive), legacy.BOARD_USER + "@" + legacy.BOARD_HOST + ":" + remote + "/bundle.tar.gz",
                            attempts=2)
        require(result.returncode == 0, "Transferring the isolated ONNX candidate failed")
        remote_run("cd " + remote + " && echo '" + digest + "  bundle.tar.gz' | sha256sum -c -"
                   " && tar -xzf bundle.tar.gz && touch .bundle_" + digest)
    reports = {}
    for config in CONFIGS:
        directory = remote + "/engines/" + config
        line = remote_run("sha256sum " + directory + "/model.onnx").split()[0]
        require(line == hashes[config], "Board ONNX identity differs: " + config)
        remote_run("cd " + remote + " && python3 g2_board_build.py --root engines/" + config
                   + " --run-root engines --parse-only")
        receipt = json.loads(remote_run("cat " + directory + "/parse_only.json"))
        require(receipt["status"] == "PARSED" and receipt["onnx_sha256"] == hashes[config],
                "Board parse receipt differs from candidate: " + config)
        reports[config] = receipt
    (local / "parse_only.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


def build(local, remote, config, digest):
    prefix = "cd " + remote + " && "
    subdir = "engines/" + config
    build_lock = "/home/nvidia/rampq/gate2_native/compiler.lock"
    read_receipt = prefix + "if test -f " + subdir + "/build_result.json; then cat " + subdir + "/build_result.json; fi"
    start = (prefix + "if ! test -f " + subdir + "/build_result.json; then "
             + "( nohup flock -n " + build_lock + " python3 g2_board_build.py --root " + subdir
             + " --run-root engines >>" + subdir + "/build.log 2>&1 </dev/null & ); fi"
             + " && echo BUILD_DISPATCHED")
    remote_run(start)
    time.sleep(2)
    deadline = time.monotonic() + 21600
    while time.monotonic() < deadline:
        result = legacy.ssh(read_receipt, timeout=90, attempts=1)
        if result.returncode == 0 and result.stdout.strip():
            try:
                receipt = json.loads(result.stdout)
            except json.JSONDecodeError:
                receipt = None
            if receipt is not None:
                require(receipt["onnx_sha256"] == digest, "Build receipt points to a different graph")
                require(receipt["status"] == "BUILT_AND_DESERIALIZED",
                        f"{config} build failed: {receipt.get('error')}")
                require(receipt["actual_precision_audit"] == "PASS", config + " precision audit requires review")
                (local / ("build_" + config + ".json")).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                print("Build receipt confirmed:", config, receipt["engine_sha256"], flush=True)
                return
        elif result.returncode == 0:
            status = legacy.ssh("if flock -n " + build_lock + " true; then echo IDLE; else echo BUILDING; fi",
                                timeout=90, attempts=1)
            if status.returncode == 0 and status.stdout.strip() == "IDLE":
                # Recheck the receipt after release of the builder lock.
                check = legacy.ssh(read_receipt, timeout=90, attempts=1)
                if check.returncode == 0 and not check.stdout.strip():
                    legacy.ssh(prefix + "tail -n 16 " + subdir + "/build.log", attempts=1, timeout=60)
                    raise RuntimeError("Board build stopped without a receipt")
        time.sleep(30)
    raise RuntimeError("Still waiting for a build receipt for " + config)


def smoke(local, remote, config, digest):
    build(local, remote, config, digest)
    raw_dir = "raw_" + config
    relative = " && python3 g2_board_dump_raw.py --engine-root engines --list image_list.jsonl"
    remote_run("cd " + remote + relative + " --out " + shlex.quote(raw_dir)
               + " --configs " + config + " --limit " + str(SAMPLE_COUNT))
    result = legacy.scp(legacy.BOARD_USER + "@" + legacy.BOARD_HOST + ":" + remote + "/" + raw_dir,
                        str(local), recursive=True, attempts=3)
    require(result.returncode == 0, "Retrieving the native TensorRT smoke outputs failed")
    python("g2_verify_engines.py", "--trt-dump", local / raw_dir, "--output", local / ("verify_" + config),
           "--onnx-root", NATIVE_ROOT, "--images", local / "bundle" / "images", "--require-graph-hash")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "parse", "smoke"), default="prepare")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=[CONFIGS[0]],
                        help="Smoke configurations in order. Stop after the first failed numerical check.")
    args = parser.parse_args()
    local, remote, hashes = prepare()
    if args.stage in ("parse", "smoke"):
        stage_board(local, remote, hashes)
    if args.stage == "smoke":
        for config in dict.fromkeys(args.configs):
            smoke(local, remote, config, hashes[config])


if __name__ == "__main__":
    main()
