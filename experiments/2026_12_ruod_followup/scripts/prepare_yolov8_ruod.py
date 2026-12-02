"""Freeze RUOD-R splits for a YOLOv8 cross-architecture experiment."""

import hashlib
import json
import os
from pathlib import Path
import random

import yaml


SOURCE = Path(os.environ.get("RAMPQ_RUOD_DATA", "data/RUOD-R")).resolve()
STAGE = Path(os.environ.get("RAMPQ_GATE0_STAGE", Path(__file__).resolve().parents[1])).resolve()
OUTPUT = STAGE / "artifacts/yolov8_ruod_20261201"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(exist_ok=False, parents=True)
    names = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish", 4: "fish",
             5: "corals", 6: "diver", 7: "cuttlefish", 8: "turtle", 9: "jellyfish"}
    sets = {}
    for split in ("train", "val"):
        images = sorted((SOURCE / "images" / split).glob("*.jpg"))
        if len(images) != {"train": 9800, "val": 4200}[split]:
            raise ValueError(f"Unexpected {split} count: {len(images)}")
        rows = []
        for index, image in enumerate(images):
            label = SOURCE / "labels" / split / (image.stem + ".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            rows.append({"path": str(image), "sha256": digest(image), "label_sha256": digest(label)})
            if (index + 1) % 2000 == 0:
                print(f"Hashed {split}: {index + 1}/{len(images)}", flush=True)
        sets[split] = rows
    pool = sets["val"].copy()
    random.Random(20261201).shuffle(pool)
    used, development, holdout = set(), [], []
    for row in pool:
        if row["sha256"] in used:
            continue
        used.add(row["sha256"])
        if len(development) < 350:
            development.append(row)
        else:
            holdout.append(row)
        if len(holdout) == 350:
            break
    if len(development) != 350 or len(holdout) != 350:
        raise ValueError("Insufficient unique validation images")
    train = [row for row in sets["train"] if row["sha256"] not in used]
    if not train:
        raise ValueError("Empty training split")
    for name, rows in (("train", train), ("dev", development), ("holdout", holdout)):
        (OUTPUT / f"{name}.txt").write_text("".join(row["path"] + "\n" for row in rows), encoding="utf-8")
    config = {"path": str(SOURCE), "train": str(OUTPUT / "train.txt"),
              "val": str(OUTPUT / "dev.txt"), "names": names}
    (OUTPUT / "dataset.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest = {"seed": 20261201, "source": str(SOURCE), "train": train,
                "development": development, "holdout": holdout,
                "excluded_training_duplicates": len(sets["train"]) - len(train),
                "note": "Exact-content duplicates excluded from training. Development used for model selection and analysis; holdout reserved."}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(train)} train, {len(development)} dev and {len(holdout)} holdout images", flush=True)


if __name__ == "__main__":
    main()
