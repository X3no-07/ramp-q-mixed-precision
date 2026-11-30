"""One-command, resumable driver for the Orin NX Gate 2 experiment.

Stages, in order:

``verify``   local checks: frozen bundle hashes, checkpoint identity, the three calibration
              draws, the preprocessing/NMS equivalence and the engine graphs.
``package``  assemble the board bundle: engine graphs, build specifications, scripts, image list.
``push``     transfer the bundle to the Orin NX over the USB network and unpack it.
``build``    compile every engine on the board and pull the precision audits back.
``pilot``    run a small fixed image list, benchmark the latency and pull the detections.
``full``     run the whole AU-AIR cohort on the board and pull the detections.
``score``    score the pulled detections with the frozen matcher and write the final summary.

Every stage writes a completion marker, so re-running the command continues instead of
repeating finished work.  All computation stays on the Windows PC and the Orin NX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
SCRIPTS = STAGE / "scripts"
ARTIFACTS = STAGE / "artifacts"
STATE = ARTIFACTS / "run_state"

SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"
KEY = Path(r"<CONFIGURE_SSH_KEY>")
BOARD_HOST = "JETSON_HOST"
BOARD_USER = "nvidia"
BOARD_ROOT = "/home/nvidia/rampq/gate2"

COHORT = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\cohort.json")
IMAGE_ROOT = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\source\images")
PYTHON = Path(r"D:\视觉边缘研究\05_水下小目标检测_工程\检测工程\.venv\Scripts\python.exe")
# The board bundle carries the AU-AIR JPEG files, so it lives on D: where there is space.
BUNDLE_DIR = Path(r"D:\视觉边缘研究\VisDrone_AU-AIR_external\gate2_bundle")

STAGES = ("verify", "package", "push", "build", "pilot", "full", "score")

try:  # The Windows console defaults to GBK; the project files and the board speak UTF-8.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHILD_ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def log(message: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), message), flush=True)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: List[str], **kwargs) -> subprocess.CompletedProcess:
    kwargs.setdefault("env", CHILD_ENV)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, encoding="utf-8", errors="replace", **kwargs)
    if result.stdout:
        print(result.stdout, flush=True)
    return result


def ssh(command: str, timeout: int = 3600, attempts: int = 5) -> subprocess.CompletedProcess:
    """Run a command on the board, retrying through the flaky USB link."""
    last = None
    for attempt in range(attempts):
        last = run([SSH, "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
                    "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=6",
                    "%s@%s" % (BOARD_USER, BOARD_HOST), command], timeout=timeout)
        if last.returncode == 0:
            return last
        log("ssh failed (attempt %d/%d), retrying" % (attempt + 1, attempts))
        time.sleep(8)
    return last


def scp(source: str, target: str, timeout: int = 7200, recursive: bool = False,
        attempts: int = 5) -> subprocess.CompletedProcess:
    command = [SCP]
    if recursive:
        command.append("-r")
    command += ["-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=6", source, target]
    last = None
    for attempt in range(attempts):
        last = run(command, timeout=timeout)
        if last.returncode == 0:
            return last
        log("scp failed (attempt %d/%d), retrying" % (attempt + 1, attempts))
        time.sleep(10)
    return last


def marker(stage: str) -> Path:
    return STATE / ("%s.json" % stage)


def completed(stage: str) -> Dict[str, Any]:
    path = marker(stage)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def mark(stage: str, payload: Dict[str, Any]) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    payload = dict(payload, stage=stage, completed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    marker(stage).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------

def stage_verify(args) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    result = run([str(PYTHON), str(SCRIPTS / "g2_checkpoint_identity.py")])
    assert result.returncode == 0, "Checkpoint identity check failed"
    identity = json.loads((ARTIFACTS / "checkpoint_identity" / "checkpoint_identity.json").read_text(encoding="utf-8"))
    report["checkpoint_identity"] = identity["comparison"]
    report["g1_layers"] = identity["g1_layers"]

    result = run([str(PYTHON), str(SCRIPTS / "g2_verify_equivalence.py"), "--samples", "6"])
    assert result.returncode == 0, "Preprocessing and NMS equivalence check failed"
    equivalence = json.loads((ARTIFACTS / "equivalence" / "preprocessing_nms_equivalence.json").read_text(encoding="utf-8"))
    report["preprocessing_nms_equivalence"] = {k: equivalence[k] for k in
                                               ("status", "samples", "input_tensor_mismatches",
                                                "detection_mismatches")}

    for draw in args.draws:
        path = ARTIFACTS / "onnx_fused" / ("draw%d" % draw) / "manifest.json"
        assert path.is_file(), "Missing engine graph for draw %d; run g2_build_onnx.py first" % draw
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["activation_scales_identical_outside_g1"], \
            "Draw %d: the two INT8 graphs do not share identical frozen ranges outside G1" % draw
        report.setdefault("onnx", {})["draw%d" % draw] = {
            "calibration_run": manifest["calibration_run"],
            "calibration_seed": manifest["calibration_seed"],
            "graphs": {k: v["sha256"] for k, v in manifest["graphs"].items()},
            "activation_scales_identical_outside_g1": True,
        }

    board = ssh("cat /proc/device-tree/model; echo; cat /etc/nv_tegra_release; "
                "/usr/sbin/nvpmodel -q 2>/dev/null | head -1; "
                "python3 -c \"import tensorrt;print('TensorRT',tensorrt.__version__)\"")
    board_lines = [line for line in board.stdout.splitlines() if line.strip()]
    frozen = {
        "schema": "rampq.gate2.experiment_manifest/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "board": {
            "model": board_lines[0] if board_lines else None,
            "jetson_linux": board_lines[1] if len(board_lines) > 1 else None,
            "power_mode": board_lines[2] if len(board_lines) > 2 else None,
            "tensorrt": board_lines[3] if len(board_lines) > 3 else None,
            "host": BOARD_HOST,
        },
        "draws": report.get("onnx", {}),
        "frozen_inputs": json.loads(
            (ARTIFACTS / "checkpoint_identity" / "checkpoint_identity.json").read_text(encoding="utf-8")
        )["current"],
        "scripts": {name: sha256_file(SCRIPTS / name) for name in sorted(os.listdir(SCRIPTS))
                    if name.endswith(".py")},
        "preprocessing_nms_equivalence": {
            "status": report["preprocessing_nms_equivalence"]["status"],
            "sha256": sha256_file(ARTIFACTS / "equivalence" / "preprocessing_nms_equivalence.json"),
        },
        "cohort": {"path": str(COHORT), "sha256": sha256_file(COHORT),
                   "images": len(json.loads(COHORT.read_text(encoding="utf-8")))},
        "scoring_contract": {
            "primary_metric": "G1 minus full INT8 in total true positives at the floating-point "
                              "engine's false-positive count, over all eligible targets",
            "match_iou": 0.5, "reference_threshold": 0.25,
            "tie_order": "image order, then saved detection order within an image",
        },
    }
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "experiment_manifest.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    report["experiment_manifest"] = str(STATE / "experiment_manifest.json")
    log("verify: frozen inputs, checkpoint identity, preprocessing equivalence and graphs confirmed")
    return report


def stage_package(args) -> Dict[str, Any]:
    output = BUNDLE_DIR
    output.mkdir(parents=True, exist_ok=True)
    command = [str(PYTHON), str(SCRIPTS / "g2_package.py"), "--draws"] + [str(d) for d in args.draws] + [
        "--output", str(output), "--cohort", str(COHORT), "--image-root", str(IMAGE_ROOT),
        "--copy-images"]
    wants_full = "full" in args.stage or "all" in args.stage
    if not wants_full and args.pilot_images:
        command += ["--limit", str(args.pilot_images)]
    result = run(command)
    assert result.returncode == 0, "Packaging failed"
    manifest = json.loads((output / "bundle_manifest.json").read_text(encoding="utf-8"))
    log("package: %d engines, %d images" % (len(manifest["engines"]), manifest["image_count"]))
    return {"bundle_manifest": manifest, "bundle_dir": str(output), "full_cohort": bool(wants_full)}


def stage_push(args) -> Dict[str, Any]:
    output = BUNDLE_DIR
    archive = output.parent / "gate2_bundle.tar.gz"
    if archive.is_file():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as handle:
        for name in sorted(os.listdir(output)):
            handle.add(str(output / name), arcname=name)
    log("push: archive is %.1f MB" % (archive.stat().st_size / 1e6))
    result = ssh("mkdir -p %s" % BOARD_ROOT)
    assert result.returncode == 0, "Could not create the board working directory"
    result = scp(str(archive), "%s@%s:%s/gate2_bundle.tar.gz" % (BOARD_USER, BOARD_HOST, BOARD_ROOT))
    assert result.returncode == 0, "Transfer to the board failed"
    remote = ("tar -xzf %s/gate2_bundle.tar.gz -C %s && "
              "cd %s && python3 -c \"import json;"
              "m=json.load(open('bundle_manifest.json'));"
              "print('bundle ok', len(m['engines']), 'engines', m['image_count'], 'images')\""
              % (BOARD_ROOT, BOARD_ROOT, BOARD_ROOT))
    result = ssh(remote)
    assert result.returncode == 0, "Unpacking on the board failed"
    log("push: bundle unpacked on the Orin NX")
    return {"archive_bytes": archive.stat().st_size}


def engine_fingerprint(engine_root: Path, configs: List[str]) -> str:
    """Short digest of the engine bytes, used to name result directories.

    Every result directory is named after the engines that produced it, so a later run with
    different engine bytes can never resume from, or be confused with, an older result.
    """
    digest = hashlib.sha256()
    for config in configs:
        path = Path(engine_root) / config / "model.engine"
        digest.update(config.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
        digest.update(bytes.fromhex(hashlib.sha256(path.read_bytes()).hexdigest()[:16]))
    return digest.hexdigest()[:10]


def engine_config_list(draws) -> List[str]:
    configs = ["fp16"]
    for draw in draws:
        configs += ["int8_d%d" % draw, "int8_g1_d%d" % draw]
    return configs


def stage_build(args) -> Dict[str, Any]:
    configs = engine_config_list(args.build_draws)
    for config in configs:
        # The board script reuses an engine that was already compiled from the current graph and
        # only re-runs the deserialisation and the precision audit.
        #
        # The build is started detached from the SSH session.  The USB link to the board dropped
        # during an earlier long build and killed the compiler mid-run, so the process is put in
        # its own session and the progress is polled instead.
        current = ssh("sha256sum %s/engines/%s/model.onnx 2>/dev/null | cut -d' ' -f1"
                      % (BOARD_ROOT, config))
        graph_sha = (current.stdout or "").strip().split()[0] if (current.stdout or "").strip() else ""
        # The subshell detaches the compiler completely: the parent shell exits at once, so the
        # SSH channel closes and the call returns immediately instead of waiting for the build.
        start = ("cd %s && rm -f engines/%s/build_result.json && "
                 "( nohup setsid python3 g2_board_build.py --root engines/%s --run-root engines "
                 "--max-build-seconds %d "
                 "> engines/%s/build.log 2>&1 < /dev/null & ) ; echo started"
                 % (BOARD_ROOT, config, config, args.build_seconds, config))
        try:
            ssh(start, timeout=90)
        except Exception as error:
            log("build: start call for %s reported %s, polling anyway" % (config, type(error).__name__))
        log("build: compiling %s on the board (detached)" % config)
        deadline = time.time() + args.build_timeout
        while True:
            time.sleep(30)
            probe = ssh("cat %s/engines/%s/build_result.json 2>/dev/null" % (BOARD_ROOT, config))
            text = probe.stdout or ""
            if not text.strip():
                time.sleep(5)
                probe = ssh("cat %s/engines/%s/build_result.json 2>/dev/null" % (BOARD_ROOT, config))
                text = probe.stdout or ""
            if '"status"' not in text:
                if time.time() > deadline:
                    raise RuntimeError("Timed out while compiling %s" % config)
                continue
            try:
                record = json.loads(text)
            except Exception:
                continue
            if record.get("status") not in ("BUILT_AND_DESERIALIZED",
                                            "BUILD_OR_CONTRACT_VALIDATION_FAILED"):
                continue
            if graph_sha and record.get("onnx_sha256") != graph_sha:
                # A stale record from an earlier graph; the build is still running.
                continue
            assert record.get("status") == "BUILT_AND_DESERIALIZED", \
                "Engine build failed for %s: %s" % (config, str(record.get("error"))[:300])
            break

    local_dir = ARTIFACTS / "board_engines"
    local_dir.mkdir(parents=True, exist_ok=True)
    result = scp("%s@%s:%s/engines" % (BOARD_USER, BOARD_HOST, BOARD_ROOT), str(local_dir), recursive=True)
    assert result.returncode == 0, "Pulling the engine audits failed"
    audits = {}
    for config in configs:
        path = local_dir / "engines" / config / "precision_audit.json"
        assert path.is_file(), "Missing precision audit for %s" % config
        audit = json.loads(path.read_text(encoding="utf-8"))
        audits[config] = {"status": audit["status"], "verified_int8_convs": audit["verified_int8_convs"],
                          "fp16_weight_convs": audit["fp16_weight_convs"], "errors": audit["errors"][:5]}
        log("build: %-14s verified INT8=%d FP16-weights=%d status=%s"
            % (config, audit["verified_int8_convs"], audit["fp16_weight_convs"], audit["status"]))
    return {"audits": audits, "configs": configs}


def _run_board_stage(args, name: str, list_name: str, output_name: str, limit: int) -> Dict[str, Any]:
    configs = engine_config_list(args.build_draws)
    remote = ("cd %s && python3 g2_board_run.py --engine-root engines --list %s "
              "--output %s --configs %s" % (BOARD_ROOT, list_name, output_name, " ".join(configs)))
    if limit:
        remote += " --limit %d" % limit
    log("%s: running %s on the board" % (name, list_name))
    result = ssh(remote, timeout=86400)
    assert result.returncode == 0, "Board inference failed during %s" % name
    local_dir = ARTIFACTS / name
    local_dir.mkdir(parents=True, exist_ok=True)
    result = scp("%s@%s:%s/%s" % (BOARD_USER, BOARD_HOST, BOARD_ROOT, output_name), str(local_dir),
                  recursive=True)
    assert result.returncode == 0, "Pulling the %s results failed" % name
    return {"output": str(local_dir / output_name)}


def stage_pilot(args) -> Dict[str, Any]:
    configs = engine_config_list(args.build_draws)
    latency_configs = list(configs)
    if ssh("test -f %s/engines/fp16_noprofile/model.engine" % BOARD_ROOT).returncode == 0:
        latency_configs.append("fp16_noprofile")
    fingerprint = engine_fingerprint(BOARD_ROOT, latency_configs)
    latency_dir = "latency_" + fingerprint
    remote = ("cd %s && python3 g2_board_latency.py --engine-root engines --list image_list.jsonl "
              "--output %s --configs %s --warmup 30 --repeats 5 --images 50"
              % (BOARD_ROOT, latency_dir, " ".join(latency_configs)))
    log("pilot: latency benchmark on the board")
    result = ssh(remote, timeout=7200)
    assert result.returncode == 0, "Latency benchmark failed"
    local_dir = ARTIFACTS / "pilot"
    local_dir.mkdir(parents=True, exist_ok=True)
    result = scp("%s@%s:%s/%s" % (BOARD_USER, BOARD_HOST, BOARD_ROOT, latency_dir), str(local_dir),
                  recursive=True)
    assert result.returncode == 0, "Pulling the latency results failed"
    report = json.loads((local_dir / latency_dir / "latency.json").read_text(encoding="utf-8"))
    log("pilot: latency p50/p95 per engine")
    for config, values in report["per_config"].items():
        log("  %-14s engine p50=%.3f ms p95=%.3f ms | pipeline p50=%.3f ms p95=%.3f ms"
            % (config, values["engine_latency_ms"]["p50"], values["engine_latency_ms"]["p95"],
               values["pipeline_latency_ms"]["p50"], values["pipeline_latency_ms"]["p95"]))

    # Pilot accuracy run on the same fixed image list, so a preliminary matched-false-positive
    # comparison is available before the full cohort is run.  The output directory is named
    # after the engine fingerprint, so an older result can never be reused.
    detections_dir = "detections_pilot_" + engine_fingerprint(BOARD_ROOT, configs)
    remote = ("cd %s && python3 g2_board_run.py --engine-root engines --list image_list.jsonl "
              "--output %s --configs %s" % (BOARD_ROOT, detections_dir, " ".join(configs)))
    log("pilot: accuracy run on the pilot image list")
    result = ssh(remote, timeout=14400)
    assert result.returncode == 0, "Pilot accuracy run failed"
    result = scp("%s@%s:%s/%s" % (BOARD_USER, BOARD_HOST, BOARD_ROOT, detections_dir), str(local_dir),
                  recursive=True)
    assert result.returncode == 0, "Pulling the pilot detections failed"
    summary = json.loads((local_dir / detections_dir / "detections_summary.json").read_text(encoding="utf-8"))
    log("pilot: %d images x %d engines, detections saved in %s"
        % (summary["images"], len(summary["configs"]), detections_dir))
    return {"latency": {c: {"engine_p50": v["engine_latency_ms"]["p50"],
                            "engine_p95": v["engine_latency_ms"]["p95"],
                            "pipeline_p50": v["pipeline_latency_ms"]["p50"],
                            "pipeline_p95": v["pipeline_latency_ms"]["p95"]}
                        for c, v in report["per_config"].items()},
            "energy_measured": report["energy_measured"],
            "detections_dir": detections_dir}


def require_full_pilot() -> None:
    report_path = ARTIFACTS / "engine_equivalence" / "engine_equivalence.json"
    if not report_path.is_file():
        raise RuntimeError("完整实验需要当前引擎的板端小样本数值检查")
    report = json.loads(report_path.read_bytes())
    if report.get("overall") != "PASS":
        raise RuntimeError("板端小样本数值检查尚未通过。全量运行已暂停。")
    proof_root = ARTIFACTS / "board_engines" / "engines"
    for config in engine_config_list([1]):
        path = proof_root / config / "build_result.json"
        if not path.is_file():
            raise RuntimeError("缺少板端编译回执：" + config)
        receipt = json.loads(path.read_bytes())
        if (receipt.get("actual_precision_audit") != "PASS"
                or report.get("engine_sha256", {}).get(config) != receipt.get("engine_sha256")
                or report.get("onnx_sha256", {}).get(config) != receipt.get("onnx_sha256")):
            raise RuntimeError("小样本数值检查未绑定当前引擎和 ONNX：" + config)


def stage_full(args) -> Dict[str, Any]:
    require_full_pilot()
    package = completed("package")
    cohorts = json.loads(COHORT.read_bytes())
    if not package.get("full_cohort") or package.get("bundle_manifest", {}).get("image_count") != len(cohorts):
        raise RuntimeError("当前板端包只用于试跑。请先准备并同步完整图片名单。")
    configs = engine_config_list(args.build_draws)
    output_name = "detections_full_" + engine_fingerprint(BOARD_ROOT, configs)
    return _run_board_stage(args, "full", "image_list.jsonl", output_name, 0)


def stage_score(args) -> Dict[str, Any]:
    candidates = sorted((ARTIFACTS / "full").glob("detections_full_*"),
                        key=lambda path: path.stat().st_mtime) if (ARTIFACTS / "full").is_dir() else []
    detections = candidates[-1] if candidates else None
    limit = 0
    if detections is None:
        candidates = sorted((ARTIFACTS / "pilot").glob("detections_pilot_*"),
                            key=lambda path: path.stat().st_mtime)
        assert candidates, "No board detections found to score"
        detections = candidates[-1]
        limit = args.pilot_images
    command = [str(PYTHON), str(SCRIPTS / "g2_score.py"), "--detections", str(detections),
               "--cohort", str(COHORT), "--output", str(ARTIFACTS / "results")]
    if limit:
        command += ["--limit", str(limit)]
    result = run(command)
    assert result.returncode == 0, "Scoring failed"
    summary = json.loads((ARTIFACTS / "results" / "final_summary.json").read_text(encoding="utf-8"))
    return {"final_summary": str(ARTIFACTS / "results" / "final_summary.json"),
            "scored_images": summary["images"], "detections": str(detections),
            "comparisons": summary["comparisons"], "repeatability": summary["repeatability"]}


HANDLERS = {
    "verify": stage_verify, "package": stage_package, "push": stage_push, "build": stage_build,
    "pilot": stage_pilot, "full": stage_full, "score": stage_score,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", nargs="+", default=["all"],
                        choices=list(STAGES) + ["all"])
    parser.add_argument("--draws", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--build-draws", type=int, nargs="+", default=None,
                        help="Calibration draws whose engines are built and run. Defaults to --draws. "
                             "The pilot only needs one draw; the full run needs all of them.")
    parser.add_argument("--pilot-images", type=int, default=200,
                        help="Images packaged for the pilot run; the full stage uses the whole cohort")
    parser.add_argument("--force", nargs="*", default=[],
                        help="Stages to re-run even if a completion marker exists")
    parser.add_argument("--build-timeout", type=int, default=21600,
                        help="Seconds to wait for one engine build on the board")
    parser.add_argument("--build-seconds", type=int, default=18000,
                        help="Seconds the board build script may spend on the TensorRT compiler")
    args = parser.parse_args()

    requested = STAGES if "all" in args.stage else [s for s in STAGES if s in args.stage]
    if "full" in requested:
        require_full_pilot()
    if args.build_draws is None:
        args.build_draws = list(args.draws)
    args.stage = requested
    STATE.mkdir(parents=True, exist_ok=True)
    for stage in requested:
        state = completed(stage)
        if state and stage not in args.force:
            log("stage %s: already completed, skipping (use --force %s to repeat)" % (stage, stage))
            continue
        log("stage %s: starting" % stage)
        started = time.time()
        payload = HANDLERS[stage](args)
        mark(stage, dict(payload, elapsed_seconds=round(time.time() - started, 1)))
        log("stage %s: done in %.1f s" % (stage, time.time() - started))

    log("all requested stages finished")


if __name__ == "__main__":
    main()
