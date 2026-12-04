"""Make deterministic train-only roles, and release val only after freezing model artifacts."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

ROLES = (("calibration0", 128), ("calibration1", 128), ("threshold", 200), ("search", 6591))
SALT = "rampq-coco2017-replication-v1"
RANKS = ("ordinary_qat", "generic_rank_qat", "diagnostic_rank_qat")
MODELS = ("yolov8n", "yolo11n")
SEEDS = (711, 712, 713)

def hashfile(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()

def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")

def digest_id(i):
    return hashlib.sha256(f"{SALT}/{i}".encode()).hexdigest()

def annotations(zip_path, split):
    with ZipFile(zip_path) as z, z.open(f"annotations/instances_{split}2017.json") as fh:
        src = json.load(fh)
    img = {a["id"]: a for a in src["images"]}
    assert len(img) == len(src["images"]) == {"train": 118287, "val": 5000}[split], "unexpected COCO release"
    cats = sorted(src["categories"], key=lambda c: c["id"])
    assert len(cats) == 80 and len({c["id"] for c in cats}) == 80
    for i, v in img.items():
        if not re.fullmatch(r"\d{12}\.jpg", v["file_name"]) or i != int(v["file_name"][:-4]):
            raise ValueError("unexpected image file name")
    return img, cats, src["annotations"]

def get_train(zip_path, out):
    imgs, cats, anns = annotations(zip_path, "train")
    order = sorted(imgs, key=digest_id)
    manifest = {"protocol": SALT, "train_annotations_sha256": hashfile(zip_path), "category_map": cats, "roles": {}}
    first = 0
    for role, count in ROLES:
        inds = order[first:first+count]
        manifest["roles"][role] = inds
        first += count
    assert len(set(order[:first])) == first
    chosen = set(order[:first])
    labels = {i: [] for i in chosen}
    for a in anns:
        if a["image_id"] in chosen:
            # Keep crowds for evaluation exclusion; training adapter must omit their box loss.
            labels[a["image_id"]].append({k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")})
    manifest["images"] = {
        i: {"file_name": imgs[i]["file_name"], "height": imgs[i]["height"], "width": imgs[i]["width"],
            "annotation": sorted(labels[i], key=lambda a: a["id"])}
        for i in sorted(chosen)
    }
    write(out, manifest)

def freeze(spec, out):
    src = json.loads(spec.read_text(encoding="utf-8"))
    runs = src["runs"]
    selected = tuple(src.get("models", MODELS))
    if not selected or (selected not in (MODELS, MODELS[:1])):
        raise ValueError("must freeze both models or predeclared first-stage YOLOv8n")
    expected = {(m, s, a) for m in selected for s in SEEDS for a in RANKS}
    if len(runs) != len(expected) or {(r["model"],r["seed"],r["arm"]) for r in runs} != expected:
        raise ValueError("freeze requires all prespecified checkpoints")
    root = spec.resolve().parent
    def artifact(name):
        p = (root / name).resolve(strict=True)
        if root not in p.parents or not p.is_file():
            raise ValueError("declared artifacts must be within the training run folder")
        return {"file": p.relative_to(root).as_posix(), "sha256": hashfile(p)}
    result = {"protocol": SALT, "development_manifest": artifact(src["development_manifest"]),
              "evaluation_code": artifact(src["evaluation_code"]), "calibration_metadata": artifact(src["calibration_metadata"]),
              "runs": [], "models": selected, "supporting_code": [artifact(x) for x in src["supporting_code"]]}
    for r in runs:
        threshold = float(r["threshold"])
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence threshold outside [0, 1]")
        result["runs"].append({"model": r["model"], "seed": r["seed"], "arm": r["arm"],
                               "threshold": threshold, "checkpoint": artifact(r["checkpoint"])})
    write(out, result)

def release(zip_path, seal, run_root, out):
    s = json.loads(seal.read_text(encoding="utf-8"))
    assert s["protocol"] == SALT and len(s["runs"]) == len(s["models"])*len(SEEDS)*len(RANKS)
    assert tuple(s["models"]) in (MODELS, MODELS[:1])
    root = run_root.resolve()
    refs = [s[k] for k in ("development_manifest", "evaluation_code", "calibration_metadata")]
    refs += [r["checkpoint"] for r in s["runs"]] + list(s["supporting_code"])
    for r in refs:
        p = (root/r["file"]).resolve(strict=True)
        if root not in p.parents or hashfile(p) != r["sha256"]:
            raise ValueError("frozen artifact changed")
    dev = json.loads((root/s["development_manifest"]["file"]).read_text(encoding="utf-8"))
    if dev["protocol"] != SALT or dev["train_annotations_sha256"] != hashfile(zip_path):
        raise ValueError("wrong source or development manifest")
    img, _, _ = annotations(zip_path, "val")
    train_ids = {x for role in dev["roles"].values() for x in role}
    if train_ids & img.keys():
        raise ValueError("train/validation leakage")
    write(out, {"protocol": SALT, "freeze_sha256": hashfile(seal), "split": "val2017", "image_ids": sorted(img)})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd, args in (
        ("train-manifest", ("zip_path", "out")),
        ("freeze", ("spec", "out")),
        ("release-val", ("zip_path", "seal", "run_root", "out")),
    ):
        q = sub.add_parser(cmd)
        for a in args:
            q.add_argument(a, type=Path)
    a = vars(p.parse_args())
    action = a.pop("action")
    {"train-manifest": get_train, "freeze": freeze, "release-val": release}[action](**a)

if __name__ == "__main__":
    main()