"""Run the frozen engine set over an image list on the Orin NX and save the detections.

The script is resumable: every finished image is committed to a SQLite checkpoint, so an
interrupted run continues where it stopped instead of repeating work.

Preprocessing and the post-NMS candidate set come from ``g2_common``, which was verified
bit-for-bit against the frozen local pipeline.  The engine outputs are therefore directly
comparable with the frozen local results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_common  # noqa: E402
import g2_board_engine  # noqa: E402

RECORD = np.dtype([("box", "<f8", (6,)), ("anchor", "<i4")])


def read_list(path: Path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--list", type=Path, required=True, help="JSONL with image_id, sha256 and path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-verify-sha", action="store_true",
                        help="Skip the per-image SHA-256 check against the cohort manifest")
    args = parser.parse_args()

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = read_list(args.list)
    if args.limit:
        rows = rows[: args.limit]

    engines = g2_board_engine.load_engines(args.engine_root, args.configs)
    describe = {config: engine.describe() for config, engine in engines.items()}
    g2_common.write_json(output / "engines.json", describe)
    print(json.dumps(describe, ensure_ascii=False, indent=2), flush=True)

    database = output / "detections.sqlite3"
    connection = sqlite3.connect(str(database))
    connection.execute("CREATE TABLE IF NOT EXISTS detections (config TEXT, image INTEGER, "
                       "payload BLOB NOT NULL, checksum BLOB NOT NULL, "
                       "PRIMARY KEY (config, image)) WITHOUT ROWID")
    connection.commit()
    done = {row[0] for row in connection.execute("SELECT image FROM detections")}
    if done:
        completed = {index for index in done}
    else:
        completed = set()

    started = time.time()
    for index, row in enumerate(rows):
        if index in completed:
            continue
        source = Path(row["path"])
        blob = source.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if not args.no_verify_sha and digest != row["sha256"]:
            raise RuntimeError("Image content changed: " + row["image_id"])
        tensor, params = g2_common.preprocess(blob)
        records = []
        for config, engine in engines.items():
            raw = engine.infer(tensor)
            if raw.shape != (1, 14, 8400) or not np.isfinite(raw).all():
                raise RuntimeError("Invalid engine output for %s on %s" % (config, row["image_id"]))
            detections, anchors = g2_common.decode_raw(raw)
            boxes = g2_common.restore_boxes(detections, anchors, params)
            packed = np.empty(len(boxes), dtype=RECORD)
            packed["box"], packed["anchor"] = boxes, anchors
            payload = packed.tobytes()
            records.append((config, index, payload, hashlib.sha256(payload).digest()))
        with connection:
            connection.executemany("INSERT OR REPLACE INTO detections VALUES (?, ?, ?, ?)", records)
        if (index + 1) % 50 == 0 or index + 1 == len(rows):
            elapsed = time.time() - started
            rate = (index + 1 - len(completed)) / max(elapsed, 1e-9)
            g2_common.write_json(output / "status.json", {
                "status": "running", "stage": "inference",
                "completed_images": index + 1, "images": len(rows), "configs": args.configs,
            })
            print("images %d/%d  %.2f img/s" % (index + 1, len(rows), rate), flush=True)

    counts = {}
    for config in args.configs:
        counts[config] = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(payload)), 0) FROM detections WHERE config=?", (config,)
        ).fetchone()
    connection.commit()
    connection.close()

    summary = {
        "schema": "rampq.gate2.board_detections/v1",
        "status": "completed",
        "images": len(rows),
        "configs": args.configs,
        "per_config": {config: {"images": counts[config][0], "payload_bytes": counts[config][1]}
                       for config in args.configs},
        "engines": describe,
        "preprocessing": "g2_common.letterbox, verified bit-for-bit against the frozen local pipeline",
        "nms": {"conf_floor": g2_common.CONF_FLOOR, "iou_thres": g2_common.IOU_THRESH,
                "max_det": g2_common.MAX_DET, "max_nms": g2_common.MAX_NMS,
                "max_wh": g2_common.MAX_WH, "agnostic": False, "multi_label": False},
        "detections_sha256": g2_common.sha256_file(database),
    }
    g2_common.write_json(output / "detections_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
