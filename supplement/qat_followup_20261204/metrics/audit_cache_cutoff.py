"""Check cached decoder global top-K against the observed operating cutoffs."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("prediction_root", type=Path)
p.add_argument("metrics", type=Path, nargs="?")
p.add_argument("--output", required=True, type=Path)
a = p.parse_args()
data = json.loads(a.metrics.read_text(encoding="utf-8")) if a.metrics else None
audit = {}
for model in sorted(a.prediction_root.glob("yolo*")):
    audit[model.name] = {}
    for folder in sorted(p for p in model.iterdir() if p.name.endswith(("_test", "_threshold"))):
        capped_min = []
        cap_score_missing_some_categories = 0
        all_scores_sorted = True
        test_images = 0
        for f in sorted(folder.glob("images_*.npz")):
            with np.load(f, allow_pickle=False) as b:
                offsets, rows = b["offsets"], b["xyxy_score_class"]
                test_images += len(offsets)-1
                for i,j in zip(offsets[:-1], offsets[1:]):
                    row = rows[i:j]
                    all_scores_sorted &= bool(np.all(row[:-1,4] >= row[1:,4]))
                    if j-i == 1000:
                        capped_min.append(float(row[:,4].min()))
                        cats = np.bincount(row[:,5].astype(int), minlength=10)
                        cap_score_missing_some_categories += int((cats < 100).any())
        assert test_images == (1850 if folder.name.endswith("_test") else 200) and all_scores_sorted
        value = max(capped_min, default=0.)
        result = {"images_with_1000_predictions": len(capped_min),
                  "highest_last_retained_score_in_capped_image": value,
                  "capped_images_with_some_categories_below_100": cap_score_missing_some_categories}
        is_test = folder.name.endswith("_test")
        run_key = folder.name.removesuffix("_test" if is_test else "_threshold")
        if data:
            run = data["models"][model.name]["runs"][run_key]
            if is_test:
                for kind in ("matched_test", "transferred_test"):
                    if kind in run:
                        result[kind] = {rate: bool(p["cut"] > max(value, .001))
                                        for rate,p in run[kind].items()}
            else:
                result["selection_on_threshold_split"] = {
                    rate: bool(p["cut"] > max(value, .001))
                    for rate,p in run["transferred_test"].items()
                }
        audit[model.name][run_key if is_test else folder.name] = result
a.output.write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n", encoding="utf-8")
for model, runs in audit.items():
    print(model, sum(r["images_with_1000_predictions"] for r in runs.values()),
          "capped image-runs; highest cap boundary",
          max(r["highest_last_retained_score_in_capped_image"] for r in runs.values()), flush=True)