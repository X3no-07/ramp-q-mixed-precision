"""Apply operating thresholds fitted on the development images to the supplemental images."""

from collections import Counter
from pathlib import Path

import numpy as np

from score_g1_pair_followup import PREVIOUS, atomic_json, load_truths, read_json, score_arm, sha


def prepare(root, selection, excluded, run):
    truths = load_truths(root, selection)
    ids = [gt.target_id for rows in truths for gt in rows]
    if ids != read_json(run / "target_ids.json"):
        raise ValueError(f"Target order differs from saved predictions for {run}")
    image_mask = np.asarray([name not in excluded for name in selection])
    target_mask = np.repeat(image_mask, [len(rows) for rows in truths])
    return [rows for rows, keep in zip(truths, image_mask) if keep], image_mask, target_mask


def main():
    artifacts = PREVIOUS.parent
    development = artifacts / "g1_pair_development/full_20261130"
    followup = artifacts / "g1_pair_followup_20261201"
    protocol = read_json(PREVIOUS / "protocol.json")
    frozen = read_json(followup / "protocol.json")
    audit = read_json(followup / "full/fixed_fp_without_calibration_duplicates.json")
    for run in (development, followup / "full"):
        if read_json(run / "contract.json")["protocol_sha256"] != sha(PREVIOUS / "protocol.json"):
            raise ValueError(f"Unexpected protocol for {run}")
    if read_json(followup / "full/contract.json")["followup_protocol_sha256"] != sha(followup / "protocol.json"):
        raise ValueError("Supplemental image manifest differs from inference")
    dev, dev_images, dev_targets = prepare(Path(protocol["dataset_root"]), protocol["selection"], set(), development)
    new, new_images, new_targets = prepare(followup / "inputs", frozen["selection"],
                                           set(audit["excluded_images"]), followup / "full")
    ids = np.array([gt.target_id for rows in new for gt in rows])
    areas = np.array([(gt.box[2] - gt.box[0]) * (gt.box[3] - gt.box[1]) for rows in new for gt in rows])
    rates = frozen["budgets_fp_per_image"]
    budgets = [len(dev) * rate for rate in rates]
    arms = ("Q", "stem", "pair_5", "G1")
    operating_points, transitions = [], []
    for draw in range(5):
        masks = {}
        for arm in arms:
            relative = Path(f"draw{draw}") / arm
            fixed = score_arm(development / relative, dev, budgets, protocol["primary_conf"],
                              protocol["match_iou"], dev_images, dev_targets)
            thresholds = {budget: row[0] for budget, row in fixed.items()}
            transferred = score_arm(followup / "full" / relative, new, budgets, protocol["primary_conf"],
                                    protocol["match_iou"], new_images, new_targets, thresholds_by_budget=thresholds)
            for rate, budget in zip(rates, budgets):
                threshold, hits, fp = transferred[budget]
                masks[arm, rate] = hits
                operating_points.append(dict(draw=draw, arm=arm, nominal_fp_per_image=rate,
                                             development_fp=fixed[budget][2], threshold=threshold,
                                             observed_fp=fp, hits=int(hits.sum()), small_hits=int(hits[areas <= 1024].sum())))
        for rate in rates:
            for baseline in ("Q", "stem", "G1"):
                pair, base = masks["pair_5", rate], masks[baseline, rate]
                transitions.append(dict(draw=draw, nominal_fp_per_image=rate, baseline=baseline,
                                        pair_only=ids[pair & ~base].tolist(), baseline_only=ids[base & ~pair].tolist()))
        print(f"Transferred draw {draw + 1}/5", flush=True)
    recurrence = {}
    for rate in rates:
        group = [r for r in transitions if r["nominal_fp_per_image"] == rate and r["baseline"] == "G1"]
        recurrence[rate] = {key: dict(Counter(target for row in group for target in row[key]).most_common())
                            for key in ("pair_only", "baseline_only")}
    atomic_json(followup / "full/transferred_thresholds.json", {
        "method": "Fit each draw and configuration threshold on the 350 development images. Apply unchanged to 348 supplemental images. Observed false-positive counts may differ.",
        "development_images": len(dev), "supplemental_images": len(new), "excluded_images": audit["excluded_images"],
        "target_count": len(ids), "operating_points": operating_points, "two_layer_transitions": transitions,
        "two_vs_six_recurrence_across_draws": recurrence})


if __name__ == "__main__":
    main()
