"""Freeze the RUOD single-pass scoring experiment and cache fresh-image Q predictions."""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import traceback

BASE = Path(os.environ.get("RAMPQ_RUOD_OUTPUT", "artifacts/ruod_followup")).resolve()
RUN = BASE / "single_pass_scorer_v1"
LOG = RUN / "progress.log"
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUN / "runtime_settings"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def log(message):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def order(key, digest):
    return hashlib.sha256(f"{key}/{digest}".encode("ascii")).hexdigest()


def lock_json(path, obj):
    from run_strong_calibration_development import atomic_json
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise ValueError(f"Frozen inputs or settings changed: {path}")
    else:
        atomic_json(path, obj)


def freeze_inputs(q, plan, manifest, settings, weights):
    from run_strong_calibration_development import sha
    old = q.STAGE / "artifacts/20261103_strong_calibration_development/protocol.json"
    supplement = q.STAGE / "artifacts/g1_pair_followup_20261201/protocol.json"
    orin_stage = Path(os.environ.get("RAMPQ_ORIN_STAGE", q.STAGE.parent / "02_gate05_orin_deployment"))
    orin = orin_stage / "artifacts/gate05/data_v1/manifest.json"
    source = Path(manifest["source"])
    a, b, c = [q.read(p) for p in (old, supplement, orin)]
    excluded = {x["sha256"] for k in ("train", "development", "holdout") for x in manifest[k]}
    excluded.update(v["sha256"] for k, v in a["inputs"].items() if k.startswith("images/"))
    excluded.update(v for k, v in b["sha256"].items() if k.startswith("images/"))
    excluded.update(x["image_sha256"] for group in c["data"].values() for x in group)
    dev = sorted(range(350), key=lambda i: order("fit-20261202", manifest["development"][i]["sha256"]))
    paths = sorted((source / "images/val").glob("*.jpg"))
    if len(paths) != 4200:
        raise ValueError(f"Expected 4200 source validation images, found {len(paths)}")
    candidates = {}
    for index, path in enumerate(paths, 1):
        digest = sha(path)
        if digest not in excluded:
            candidates.setdefault(digest, path)
        if index % 1000 == 0:
            log(f"PREPARE  checked image identities {index}/{len(paths)}")
    digests = sorted(candidates, key=lambda d: order("fresh-20261202", d))[:700]
    if len(digests) != 700:
        raise ValueError("Too few unique fresh validation images")
    fresh = []
    for digest in digests:
        path = candidates[digest]
        label = q.gate0.label_path_for(path, source, "val")
        fresh.append({"path": str(path), "sha256": digest, "label_sha256": sha(label)})
    evaldir = BASE / "evaluation"
    legacy = q.read(evaldir / "contract.json")
    expected_marker = {"images": 350, "draws": 5, "contract_sha256": sha(evaldir / "contract.json")}
    if (q.read(evaldir / "development_inference_completed.json") != expected_marker
            or legacy["best_sha256"] != sha(weights) or legacy["plan_sha256"] != q.PLAN_HASH
            or legacy["manifest_sha256"] != settings["manifest_sha256"] or legacy["smoke"]):
        raise ValueError("Cached development predictions are not from the expected full experiment")
    blocks = sorted(evaldir.glob("draw[0-4]/development/Q/images_*.npz"))
    if len(blocks) != 35:
        raise ValueError("Expected 35 development Q prediction blocks")
    protocol = {
        "checkpoint_sha256": sha(weights), "source_manifest_sha256": settings["manifest_sha256"],
        "source_contract_sha256": expected_marker["contract_sha256"],
        "prior_protocol_sha256": {str(p): sha(p) for p in (old, supplement, orin)},
        "ranges_sha256": [sha(evaldir / f"draw{i}/calibration/ranges.json") for i in range(5)],
        "development_Q_sha256": {str(p.relative_to(evaldir)): sha(p) for p in blocks},
        "source": str(source), "eligible_unique_images": len(candidates),
        "fit_indices": sorted(dev[:250]), "threshold_indices": sorted(dev[250:]), "fresh": fresh,
        "draws": 5, "calibration": plan["calibration_method"], "budgets": [3, 4, 5], "primary_budget": 4,
        "pool": "Same all-convolution simulated W8A8 Q boxes for all arms. conf>=0.001, NMS IoU 0.7, max_det 1000.",
        "instability": "True target matched at confidence 0.25 on between 1 and 4 of the 5 calibration draws. Fit images only.",
        "arms": ["raw", "ordinary", "score_class_control", "unstable"],
        "features": ["logit_score", "log_relative_width", "log_relative_height", "relative_center_x",
                     "relative_center_y"] + [f"class_{i}" for i in range(10)],
        "fit": "Same post-NMS candidates in every trained arm, including all negatives. Soft targets are matched IoU or zero under class-aware one-to-one matching at IoU 0.5. Residual logistic score on 15 standardized features plus bias, image-balanced weights, 100 Adam steps, lr .03, L2 .0005. Unstable positives weighted 3x and then positive weight mass normalized. Score-class control distributes the same added positive weight per class and raw score bin among all positives in that stratum; edges .05,.1,.2,.25,.4,.6,.8. No draw identity, true labels or repeated passes needed at inference.",
        "tests": "Primary endpoint: hits on 700 fresh images at 4 actual false positives per image, averaged over five draws, unstable versus ordinary and raw. Additional budgets 3 and 5; score-class control. Separately transfer thresholds unchanged from 100 development images and report both actual hits and false positives. Report target gains/losses in each direction. Paired bootstrap resamples images jointly across arms and draws, conditional on fitted models and these draws.",
        "selection": "SHA256 with salts fit-20261202 and fresh-20261202; one row per unique image content. Excluded v8 train, development, prior holdout, and images in the three listed prior v11 protocols."}
    lock_json(RUN / "protocol.json", protocol)
    return protocol


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    log("PREPARE  loading detector and validating previous prediction cache")
    import numpy as np
    import torch
    import run_yolov8_ruod_quant as q
    from run_strong_calibration_development import atomic_json, sha
    plan, manifest, weights, settings, _ = q.checked_inputs()
    protocol = freeze_inputs(q, plan, manifest, settings, weights)
    data = [Path(row["path"]) for row in protocol["fresh"]]
    log("SPLIT_READY  fit=250 threshold=100 fresh=700; fresh image identities frozen")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20260906)
    device = torch.device("cuda:0")
    log(f"INFER  device={torch.cuda.get_device_name(0)}; five independent calibrations, Q only")
    clean = q.gate0.load_fused_model(weights, device)
    original = BASE / "evaluation"
    for draw in range(5):
        log(f"INFER  starting calibration {draw+1}/5")
        ranges = q.read(original / f"draw{draw}/calibration/ranges.json")["ranges"][plan["calibration_method"]]
        model = deepcopy(clean)
        rows = q.architecture(model)
        if set(ranges) != {r[0] for r in rows} or len(rows) != 64:
            raise ValueError("Calibration ranges do not match the trained model")
        wrappers = q.calibration.install(model, ranges, rows)
        model.cuda().eval()
        anchor = RUN / f"replay/draw{draw}"
        q.predict_split(clean, model, wrappers, {"Q": []}, [Path(manifest["development"][0]["path"])],
                        {"Q": anchor}, plan, LOG, draw)
        with np.load(anchor / "images_0000_0001.npz") as repeat, np.load(
                original / f"draw{draw}/development/Q/images_0000_0050.npz") as saved:
            if not np.array_equal(repeat["xyxy_score_class"], saved["xyxy_score_class"][:saved["offsets"][1]]):
                raise ValueError(f"Cached Q replay differs for calibration {draw+1}")
        q.predict_split(clean, model, wrappers, {"Q": []}, data, {"Q": RUN / f"fresh/draw{draw}"},
                        plan, LOG, draw)
        del model, wrappers
    files = sorted((RUN / "fresh").glob("draw[0-4]/images_*.npz"))
    if len(files) != 70:
        raise ValueError("Fresh prediction cache is incomplete")
    atomic_json(RUN / "fresh_ready.json", {"protocol_sha256": sha(RUN / "protocol.json"), "images": 700,
                "draws": 5, "block_sha256": {str(p.relative_to(RUN)): sha(p) for p in files}})
    log("INFER_DONE  all 3500 fresh image passes saved; scoring uses the same boxes for every arm")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED_PREPARE  {exc!r}")
        (RUN / "prepare_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
