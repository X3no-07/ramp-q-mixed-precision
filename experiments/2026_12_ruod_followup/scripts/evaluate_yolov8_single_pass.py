"""Compare frozen scorers at matched and transferred false-positive budgets on fresh RUOD images."""
import os
from pathlib import Path
import traceback

from prepare_yolov8_single_pass import RUN, log
from fit_yolov8_single_pass import (ARMS, changed_scores, checked_protocol, fit_budget_thresholds,
                                    image_info, matched_indices, prediction_blocks, q, raw_edges, score_boxes, sha)
from run_strong_calibration_development import atomic_json
import numpy as np


class BudgetCurve:
    """Per-image TP jumps at each distinct score, combined without splitting score ties."""
    def __init__(self, scores, edges):
        jumps = []
        for values, image_edges in zip(scores, edges, strict=True):
            changes = np.zeros(len(values), dtype=np.int16)
            det_at_score = {s: d for _, s, _, d in image_edges}
            previous = 0
            for s in sorted(det_at_score, reverse=True):
                hits = len(matched_indices(image_edges, s))
                changes[det_at_score[s]] = hits - previous
                previous = hits
            jumps.append(changes)
        merged = np.concatenate(scores)
        order = np.argsort(-merged, kind="stable")
        self.values = merged[order]
        self.image = np.repeat(np.arange(len(scores), dtype=np.int32), [len(v) for v in scores])[order]
        self.jump = np.concatenate(jumps)[order]
        self.ends = np.flatnonzero(np.r_[self.values[1:] != self.values[:-1], True]) if len(merged) else np.array([], int)
        self.tp = np.cumsum(self.jump, dtype=np.int64)[self.ends]
        self.fp = self.ends + 1 - self.tp
        if np.any(np.diff(self.fp) < 0):
            raise ValueError("False positives decreased after adding a score group")

    def point(self, budget):
        k = int(np.searchsorted(self.fp, budget, side="right")) - 1
        if k < 0:
            return None, 0, 0
        return float(self.values[self.ends[k]]), int(self.tp[k]), int(self.fp[k])

    def resampled_hits(self, weights, budget):
        # Start with an ample prefix. Extend it if any bootstrap sample can still admit detections.
        if not len(self.ends):
            return np.zeros(len(weights), np.int32)
        n_groups = min(len(self.ends), int(np.searchsorted(self.fp, 2*budget+16)) + 1)
        result = np.zeros(len(weights), dtype=np.int32)
        for start in range(0, len(weights), 32):
            batch = weights[start:start+32]
            while True:
                ends = self.ends[:n_groups]
                n = ends[-1] + 1
                w = batch[:, self.image[:n]]
                fp = np.cumsum(w * (1 - self.jump[:n]).astype(np.int32), axis=1, dtype=np.int32)[:, ends]
                if n_groups == len(self.ends) or np.all(fp[:, -1] > budget):
                    break
                n_groups = min(len(self.ends), n_groups*2)
            if np.any(np.diff(fp, axis=1) < 0):
                raise ValueError("Bootstrap FP curve is non-monotonic")
            tp = np.cumsum(w * self.jump[:n].astype(np.int32), axis=1, dtype=np.int32)[:, ends]
            last = (fp <= budget).sum(axis=1) - 1
            result[start:start+len(batch)] = np.where(last >= 0, tp[np.arange(len(batch)), last], 0)
        return result


def verify_curve():
    # Include tied scores in different images, duplicate boxes competing for two targets, and empty images.
    a = [np.array([.8,.4,.4,.1]), np.array([.8,.5,.4,.2]), np.array([])]
    e = [sorted([(.91,.4,0,1),(.92,.8,0,0),(.8,.4,1,1),(.6,.4,1,2)],reverse=True),
         sorted([(.72,.5,0,1),(.88,.4,0,2)],reverse=True), []]
    weights = np.array([[1,1,1], [2,1,0], [0,3,0], [0,0,3], [3,0,0]], dtype=np.int16)
    curve = BudgetCurve(a, e)
    for b in (0,1,2,3,4,6):
        expected = fit_budget_thresholds(a, e, [b])[b]
        if (curve.point(b)[0], curve.point(b)[2]) != expected:
            raise ValueError("Point failed independent score-tie check")
        actual = curve.resampled_hits(weights, b)
        for w, value in zip(weights, actual, strict=True):
            ids = np.repeat(np.arange(len(e)), w)
            score, _ = fit_budget_thresholds([a[i] for i in ids], [e[i] for i in ids], [b])[b]
            count = 0 if score is None else sum(len(matched_indices(e[i], score)) for i in ids)
            if value != count:
                raise ValueError("Image bootstrap failed independent duplicated-image check")


def outcome(scores, edges, truths, cut):
    threshold = float("inf") if cut is None else cut
    masks, counts = [], []
    for v, ed, (_, gt) in zip(scores, edges, truths, strict=True):
        matched = matched_indices(ed, threshold)
        masks.append(np.fromiter((t in matched for t in range(len(gt))), dtype=bool, count=len(gt)))
        counts.append((len(matched), int((v >= threshold).sum()) - len(matched)))
    return np.concatenate(masks), np.asarray(counts, dtype=np.int32)


def summarise(rows, group, fields):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group)
        groups.setdefault(key, []).append(row)
    out = []
    for key, values in groups.items():
        if len(values) != 5 or len({r["draw"] for r in values}) != 5:
            raise ValueError(f"Expected 5 calibration draws for {key}")
        row = dict(zip(group, key, strict=True))
        row.update({k: float(np.mean([v[k] for v in values])) for k in fields})
        out.append(row)
    return out


def write_report(summary):
    lines = ["# YOLOv8n 水下目标单次检测评分实验", "",
             f"检测器固定。评分器用 250 张开发图学习，用另 100 张图定分数线。在同一数据集另选的 700 张图上验证，含 {summary['targets']} 个标注目标。先按图像内容去重，筛掉清单内训练及历史评估图。各组使用完全相同的候选框。",
             "",f"训练图共有 {summary['training']['targets']} 个目标，其中 {summary['training']['unstable_targets']} 个在五套校准参数下有时过线、有时没过线。普通评分器和新评分器结构相同。新方法让这些目标在训练中占更大比重。分层对照在每个类别和原始分数区间内平均分配相同的正样本权重。",
             "", "## 在新图上对齐误报数", "",
             "下表是五套校准参数的平均命中数。每一套都是在相同的 700 张图上独立推理。这里使用测试标注对齐工作点，仅用于比较排序。", "",
             "| 每图误报预算 | 原始 INT8 | 普通评分器 | 按类别和分数加权 | 强调不稳定目标 |", "|---:|---:|---:|---:|---:|"]
    metrics = {(r["mode"], r["budget"], r["arm"]): r for r in summary["mean_metrics"]}
    for b in (3,4,5):
        vals = [metrics["matched",b,arm]["hits"] for arm in ARMS]
        lines.append("| " + " | ".join([str(b)] + [f"{n:.1f}" for n in vals]) + " |")
    lines.extend(["", "## 从开发图直接带过来的分数线", "",
                  "每个方法在开发图上以每图 4 个误报定分数线，再原样用于新图。这里同时列出实际误报和命中。", "",
                  "| 方法 | 平均命中数 | 实际每图误报 |", "|---|---:|---:|"])
    labels = {"raw":"原始 INT8", "ordinary":"普通评分器", "score_class_control":"按类别和分数加权", "unstable":"强调不稳定目标"}
    for arm in ARMS:
        r = metrics["transferred",4,arm]
        lines.append(f"| {labels[arm]} | {r['hits']:.1f} | {r['fp_per_image']:.3f} |")
    lines.extend(["", "## 主工作点的配对结果", "",
                  "每个区间都按图片配对重抽样 1,000 次，五次校准共用同一组抽到的图片。在对齐误报的分析中，每次重抽都会重新对齐误报。区间只覆盖这批图的抽样波动。", ""])
    for x in summary["primary_uncertainty"]:
        if x["mode"] == "matched":
            diff = x["delta_hits"]
            lo, hi = x["paired_95pct_interval_hits"]
            comp = next(c for c in summary["mean_changes"] if c["mode"]=="matched" and c["budget"]==4 and c["baseline"]==x["baseline"])
            lines.append(f"- 与{labels[x['baseline']]}相比，新方法平均多命中 {comp['gained']:.1f} 个、另漏掉 {comp['lost']:.1f} 个，净变化 {diff:+.1f} 个，95% 区间 [{lo:+.1f}, {hi:+.1f}]。")
    lines.extend(["", "实验使用本机模拟 W8A8 检测结果。各组只重排已有框，本轮未实测板端延迟。"
                  "完整的每组误报、命中以及分数线保存在 results.json，每个目标在每个工作点是否命中保存在 per_draw 目录。", ""])
    temp = RUN / "report.md.tmp"
    temp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temp, RUN / "report.md")


def main():
    log("CHECK_START  verifying frozen weights, score ties and image-paired bootstrap")
    verify_curve()
    p, _ = checked_protocol()
    ready = q.read(RUN / "fresh_ready.json")
    lock = q.read(RUN / "scorer_lock.json")
    from fit_yolov8_single_pass import __file__ as fitter
    if (ready["protocol_sha256"] != sha(RUN / "protocol.json") or ready["images"] != 700 or ready["draws"] != 5
            or lock["protocol_sha256"] != ready["protocol_sha256"] or lock["fitter_sha256"] != sha(Path(fitter))):
        raise ValueError("Prediction cache, scorer or protocol identity changed")
    rows = p["fresh"]
    truths = image_info(rows, Path(p["source"]))
    names = [g.target_id for _, gt in truths for g in gt]
    small = np.array([(g.box[2]-g.box[0]) * (g.box[3]-g.box[1]) <= 1024 for _, gt in truths for g in gt], bool)
    n = len(rows)
    primary = p["primary_budget"]
    reps = 1000
    weights = np.random.default_rng(20261202).multinomial(n, np.full(n, 1/n), size=reps).astype(np.int16)
    log(f"CHECK  ground truth ready: {n} images, {len(names)} unique labeled targets")
    metrics, comparisons = [], []
    boot = {(kind, arm): [np.zeros(reps),np.zeros(reps)] for kind in ("matched", "transferred") for arm in ARMS}
    out = RUN / "per_draw"
    out.mkdir(exist_ok=True)
    atomic_json(RUN / "fresh_targets.json", {"images":[r["sha256"] for r in rows], "target_ids":names,
                "targets_per_image":[len(gt) for _, gt in truths], "small_targets":int(small.sum())})
    for draw in range(5):
        scores = {arm: [] for arm in ARMS}
        edges = {arm: [] for arm in ARMS}
        for i, a in prediction_blocks(RUN / f"fresh/draw{draw}", n, ready["block_sha256"], RUN):
            shape, truth = truths[i]
            e = raw_edges(truth, a)
            for arm in ARMS:
                s = a[:, 4] if arm=="raw" else score_boxes(a, shape, lock["models"][arm])
                scores[arm].append(s)
                edges[arm].append(e if arm=="raw" else changed_scores(e, s))
        records = {}
        for arm in ARMS:
            curve = BudgetCurve(scores[arm], edges[arm])
            ref = fit_budget_thresholds(scores[arm], edges[arm], [primary*n])[primary*n]
            if (curve.point(primary*n)[0], curve.point(primary*n)[2]) != ref:
                raise ValueError("Primary operating point differs from project reference")
            for budget in p["budgets"]:
                cut, expected_tp, expected_fp = curve.point(budget*n)
                operational = lock["thresholds"][draw][arm][str(budget)][0]
                for mode, active in (("matched", cut), ("transferred", operational)):
                    mask, counts = outcome(scores[arm], edges[arm], truths, active)
                    tp, fp = map(int, counts.sum(axis=0))
                    if tp != int(mask.sum()) or (mode=="matched" and (tp,fp)!=(expected_tp,expected_fp)):
                        raise ValueError("Threshold replay disagrees with target count")
                    key = f"{arm}_{mode}_{budget}"
                    records[key+"_hits"], records[key+"_tp_fp"] = mask, counts
                    metrics.append({"draw": draw, "arm": arm, "budget": budget, "mode": mode, "threshold": active,
                                    "hits": tp, "fp":fp, "fp_per_image": fp/n, "recall_pct": 100*tp/len(names),
                                    "small_hits": int((mask & small).sum())})
                    if budget == primary:
                        btp, bfp = boot[mode,arm]
                        if mode == "matched":
                            btp += curve.resampled_hits(weights, budget*n)
                        else:
                            btp += weights @ counts[:,0]
                            bfp += weights @ counts[:,1]
            log(f"CHECK  calibration {draw+1}/5, arm={arm}, images={n}/{n}")
        for b in p["budgets"]:
            for mode in ("matched","transferred"):
                new = records[f"unstable_{mode}_{b}_hits"]
                for base in ARMS[:-1]:
                    old = records[f"{base}_{mode}_{b}_hits"]
                    gained, lost = int((new & ~old).sum()), int((old & ~new).sum())
                    comparisons.append({"draw": draw, "mode": mode, "budget": b, "baseline": base, "gained": gained,
                                        "lost": lost, "delta_hits": gained-lost})
        tmp = out / f"draw{draw}.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(f, **records)
        tmp.replace(out / f"draw{draw}.npz")
    means = summarise(metrics, ("mode","budget","arm"), ("hits","fp","fp_per_image","recall_pct","small_hits"))
    changes = summarise(comparisons, ("mode","budget","baseline"), ("gained","lost","delta_hits"))
    by_arm = {(r["mode"],r["arm"]):r for r in means if r["budget"]==primary}
    uncertainty = []
    for mode in ("matched","transferred"):
        for base in ARMS[:-1]:
            a, b = by_arm[mode,"unstable"], by_arm[mode,base]
            dtp = (boot[mode,"unstable"][0] - boot[mode,base][0]) / 5
            item = {"mode":mode, "baseline":base, "delta_hits":a["hits"]-b["hits"],
                    "paired_95pct_interval_hits":np.quantile(dtp,[.025,.975]).tolist(),
                    "delta_fp_per_image":a["fp_per_image"]-b["fp_per_image"]}
            if mode=="transferred":
                dfp = (boot[mode,"unstable"][1] - boot[mode,base][1]) / (5*n)
                item["paired_95pct_interval_fp_per_image"] = np.quantile(dfp,[.025,.975]).tolist()
            uncertainty.append(item)
    summary = {"protocol_sha256":ready["protocol_sha256"], "scorer_lock_sha256":sha(RUN/"scorer_lock.json"),
               "evaluator_sha256":sha(Path(__file__)), "images":n, "targets":len(names), "small_targets":int(small.sum()),
               "draws":5, "bootstrap_image_replicates":reps, "training":lock["training"],
               "mean_metrics":means, "mean_changes":changes, "primary_uncertainty":uncertainty,
               "per_draw_metrics":metrics, "per_draw_changes":comparisons}
    atomic_json(RUN / "results.json", summary)
    write_report(summary)
    atomic_json(RUN / "completed.json", {"results_sha256":sha(RUN/"results.json"), "report_sha256":sha(RUN/"report.md"),
                "images":n, "draws":5, "arms":4})
    log("DONE  results.json and report.md saved; all five calibrations and four methods evaluated")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED_CHECK  {exc!r}")
        (RUN / "evaluate_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
