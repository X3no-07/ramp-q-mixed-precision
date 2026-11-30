"""Score the board detections with the frozen matcher and write the final machine-readable summary.

The matcher is the frozen project matcher (``visdrone_matched_fp``) and the cohort truth is
the frozen AU-AIR truth builder (``visdrone_external_eval.truth_for``), so the board result
is produced by exactly the same code that produced the local simulation result.

The primary metric follows the frozen AU-AIR definition: G1 minus full INT8 in *total* true
positives at the floating-point engine's false-positive count, over all eligible targets.
The floating-point-anchored variant is reported next to it, because that is the number the
local simulation reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
BUNDLE = PROJECT / "04_研究路线与下一阶段" / "artifacts" / "20261107_measurement_controls" / "cloud_bundle"
sys.path.insert(0, str(BUNDLE / "lib"))
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(PROJECT / "04_研究路线与下一阶段" / "scripts"))
sys.path.insert(0, str(STAGE / "scripts"))

import g2_common  # noqa: E402
import visdrone_matched_fp as replay  # noqa: E402
import visdrone_external_eval as external  # noqa: E402

RECORD = np.dtype([("box", "<f8", (6,)), ("anchor", "<i4")])

# The local AU-AIR checkpoint and the board checkpoint name the same configurations
# differently.  The aliases let the identical scoring code run over either one.
ARM_ALIASES = {
    "fp32": "fp16",
    "int8_1": "int8_d1", "g1_1": "int8_g1_d1",
    "int8_2": "int8_d2", "g1_2": "int8_g1_d2",
    "int8_3": "int8_d3", "g1_3": "int8_g1_d3",
}


def read_arm(connection, arm: str, cohort, targets, categories, table: str, column: str) -> List[Any]:
    entries = []
    cursor = connection.execute(
        "SELECT image, payload, checksum FROM %s WHERE %s=? ORDER BY image" % (table, column), (arm,))
    for index, (stored, payload, checksum) in enumerate(cursor):
        if stored != index or index >= len(cohort) or hashlib.sha256(payload).digest() != checksum:
            raise ValueError("Invalid prediction checkpoint at %s, %s" % (arm, stored))
        data = np.frombuffer(payload, dtype=RECORD)
        boxes, anchors = data["box"], data["anchor"]
        row = cohort[index]
        # The frozen AU-AIR protocol keeps only the evaluated vehicle classes.
        keep = np.isin(boxes[:, 5].astype(np.int32), np.asarray(categories, dtype=np.int32))
        boxes, anchors = boxes[keep], anchors[keep]
        positives, ignored = targets[index]
        entries.append(replay.prepare_detections(boxes, anchors, boxes[:, 4].astype(np.float32),
                                                 positives, ignored, row["width"], row["height"], None))
    if len(entries) != len(cohort):
        raise ValueError("Incomplete prediction checkpoint for %s" % arm)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True, help="Board detections directory")
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--categories", type=int, nargs="+", default=[4, 5, 6, 9])
    parser.add_argument("--output", type=Path, default=STAGE / "artifacts" / "results")
    parser.add_argument("--reference", default="fp16", help="Floating-point reference engine name")
    parser.add_argument("--table", default="detections")
    parser.add_argument("--column", default="config")
    parser.add_argument("--arm-aliases", action="store_true",
                        help="Accept the local AU-AIR arm names (fp32, int8_1, g1_1, ...)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Score only the first N cohort rows (matches a pilot image list)")
    args = parser.parse_args()

    cohort = g2_common.read_json(args.cohort)
    if args.limit:
        cohort = cohort[: args.limit]
    categories = tuple(sorted(set(args.categories)))
    targets = [external.truth_for(row, categories) for row in cohort]
    eligible = int(sum(len(positives) for positives, _ in targets))

    database = args.detections / "detections.sqlite3"
    if not database.is_file():
        for candidate in ("predictions.sqlite3", "detections.sqlite3"):
            if (args.detections / candidate).is_file():
                database = args.detections / candidate
                break
        else:
            database = args.detections
    if not database.is_file():
        raise FileNotFoundError("No SQLite checkpoint found at " + str(args.detections))
    connection = sqlite3.connect(str(database))
    raw_names = sorted({row[0] for row in
                        connection.execute("SELECT DISTINCT %s FROM %s" % (args.column, args.table))})
    pairs = [(ARM_ALIASES.get(name, name), name) for name in raw_names] if args.arm_aliases \
        else [(name, name) for name in raw_names]
    available = [alias for alias, _ in pairs]
    print("available engine results:", available, flush=True)

    entries = {}
    operating = {}
    for arm, stored_arm in pairs:
        items = read_arm(connection, stored_arm, cohort, targets, categories, args.table, args.column)
        scores = [item.scores for item in items]
        fixed = replay.evaluate(items, scores, [replay.CONFIDENCE] * len(items))
        entries[arm] = items
        operating[arm] = {"fixed": {"hits": int(sum(np.count_nonzero(h) for h in fixed.hits)),
                                    "fp": int(fixed.fp.sum()),
                                    "detections": int(fixed.counts.sum())}}
        print("  %-14s fixed 0.25: hits=%d fp=%d detections=%d"
              % (arm, operating[arm]["fixed"]["hits"], operating[arm]["fixed"]["fp"],
                 operating[arm]["fixed"]["detections"]), flush=True)

    if args.reference not in operating:
        raise ValueError("The floating-point reference engine %r is not present" % args.reference)
    budget = operating[args.reference]["fixed"]["fp"]
    print("false-positive budget from %s at confidence 0.25: %d" % (args.reference, budget), flush=True)

    masks = {}
    for arm in available:
        if arm == args.reference:
            cutoff, matched = {"cutoff": replay.CONFIDENCE, "tie_prefix": None}, \
                replay.evaluate(entries[arm], [item.scores for item in entries[arm]],
                                [replay.CONFIDENCE] * len(items))
        else:
            cutoff, matched = replay.match_false_positives(entries[arm],
                                                           [item.scores for item in entries[arm]], budget)
        operating[arm]["matched"] = dict(
            {"hits": int(sum(np.count_nonzero(h) for h in matched.hits)),
             "fp": int(matched.fp.sum()), "detections": int(matched.counts.sum())}, **cutoff)
        masks[arm] = np.concatenate(matched.hits)
        print("  %-14s matched FP: hits=%d fp=%d cutoff=%.10f"
              % (arm, operating[arm]["matched"]["hits"], operating[arm]["matched"]["fp"],
                 operating[arm]["matched"].get("cutoff") or 0.0), flush=True)

    reference_mask = masks[args.reference]
    comparisons = []
    gains, losses = [], []
    for draw in (1, 2, 3):
        baseline, restored = "int8_d%d" % draw, "int8_g1_d%d" % draw
        if baseline not in masks or restored not in masks:
            continue
        base_fp = operating[baseline]["matched"]["fp"]
        g1_fp = operating[restored]["matched"]["fp"]
        row = {"draw": draw, "int8_fp": base_fp, "g1_fp": g1_fp,
               "exact_fp_budget": bool(base_fp == g1_fp == budget)}
        if row["exact_fp_budget"]:
            gain = ~masks[baseline] & masks[restored]
            loss = masks[baseline] & ~masks[restored]
            gains.append(gain)
            losses.append(loss)
            row.update(all_gained=int(gain.sum()), all_lost=int(loss.sum()),
                       delta_hits=int(gain.sum() - loss.sum()),
                       reference_hit_gained=int((reference_mask & gain).sum()),
                       reference_hit_lost=int((reference_mask & loss).sum()))
            print("  draw %d: G1 - INT8 = %+d (gained %d, lost %d)"
                  % (draw, row["delta_hits"], row["all_gained"], row["all_lost"]), flush=True)
        comparisons.append(row)

    repeatability = None
    if len(gains) == 3:
        always_gained = np.logical_and.reduce(gains)
        always_lost = np.logical_and.reduce(losses)
        repeatability = {
            "all_three_gained": int(always_gained.sum()),
            "all_three_lost": int(always_lost.sum()),
            "reference_hit_all_three_gained": int((reference_mask & always_gained).sum()),
            "reference_hit_all_three_lost": int((reference_mask & always_lost).sum()),
        }
        print("  all three draws: gained %d, lost %d"
              % (repeatability["all_three_gained"], repeatability["all_three_lost"]), flush=True)

    connection.close()
    summary = {
        "schema": "rampq.gate2.final_summary/v1",
        "status": "completed",
        "cohort": "VisDrone2019-DET / AU-AIR 2019 Skejby intersection",
        "images": len(cohort),
        "eligible_targets": eligible,
        "evaluated_categories": list(categories),
        "reference_engine": args.reference,
        "fp_budget": budget,
        "match_iou": 0.5,
        "reference_threshold": replay.CONFIDENCE,
        "nms_candidate_floor": replay.NMS_FLOOR,
        "equal_fp_tie_order": "Archived image order, then saved detection order within each image.",
        "operating_points": operating,
        "comparisons": comparisons,
        "repeatability": repeatability,
        "primary_metric": ("G1 minus full INT8 in total true positives at the floating-point engine's "
                            "false-positive count, over all eligible targets"),
        "detections_sha256": g2_common.sha256_file(database),
        "scorer_sha256": g2_common.sha256_file(Path(__file__)),
        "matcher_sha256": g2_common.sha256_file(Path(replay.__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    g2_common.write_json(args.output / "final_summary.json", summary)
    print(json.dumps({"comparisons": comparisons, "repeatability": repeatability},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
