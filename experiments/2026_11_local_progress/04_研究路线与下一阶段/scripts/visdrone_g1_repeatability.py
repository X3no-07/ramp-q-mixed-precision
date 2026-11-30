"""Compare per-target G1 gains and losses across three completed local 512-image draws."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

import visdrone_matched_fp as replay


ARMS = ("fp32", "int8_large", "g1_large")
EXTRA_FP_PERCENT = (1, 5)


@dataclass
class GroupScoreResult:
    fixed_before: tuple
    fixed_after: tuple
    matched_fp: int
    matched_hits: np.ndarray


@dataclass
class RunResult:
    draw: frozenset
    budget: int
    ref: np.ndarray
    base: np.ndarray
    g1: np.ndarray
    floor_states: dict
    budget_points: dict
    group_scores: GroupScoreResult | None = None
    target_counts: np.ndarray | None = None


def read_json(path):
    return json.loads(path.read_bytes())


def floor_match_states(entries):
    """Per target: 0 has no eligible edge, 1 has an edge, 2 is matched at the archive floor."""
    per_image = []
    for entry in entries:
        hits, _ = entry.match(np.ones(len(entry.scores), dtype=bool))
        states = np.zeros(entry.target_count, dtype=np.uint8)
        states[entry.edge_targets] = 1
        states[hits] = 2
        per_image.append(states)
    return np.concatenate(per_image)


def compare_group_scores(entries, accumulator, folds, budget):
    scores, _ = replay.apply_offsets(entries, accumulator, folds)
    fixed = replay.evaluate(entries, [item.scores for item in entries], [replay.CONFIDENCE] * len(entries))
    corrected = replay.evaluate(entries, scores, [replay.logit(replay.CONFIDENCE)] * len(entries))
    _, matched = replay.match_false_positives(entries, scores, budget)
    return GroupScoreResult(
        (int(fixed.fp.sum()), sum(np.count_nonzero(h) for h in fixed.hits)),
        (int(corrected.fp.sum()), sum(np.count_nonzero(h) for h in corrected.hits)),
        int(matched.fp.sum()), np.concatenate(matched.hits),
    )


def replay_run(run, task_path, members, labels, diagnose=False, fp_cost=False, group_scores=False):
    report = read_json(run / "result.json")
    inputs = read_json(run / "inputs.json")
    if (report["status"] != "completed" or report["mode"] != "full"
            or inputs["calibration_sizes"] != [64, 512] or report["images"] != len(members)):
        raise ValueError(f"Expected a completed 64/512 full run: {run}")
    if (inputs["bundle_sha256"]["task.json"] != sha256(task_path.read_bytes()).hexdigest()
            or inputs["evaluation_image_ids"] != [member["image_id"] for member in members]):
        raise ValueError(f"Evaluation cohort differs: {run}")
    draw = frozenset(row["image_sha256"] for row in inputs["calibration_members"])
    if len(draw) != 512:
        raise ValueError(f"Expected 512 distinct calibration images: {run}")
    slots = {arm: list(inputs["arms"]).index(arm) for arm in ARMS}
    entries = {arm: [] for arm in ARMS}
    if group_scores:
        _, folds, _ = replay.split_prefixes(members)
        if len(np.unique(folds)) != 2:
            raise ValueError("Group score transfer requires two non-empty prefix folds")
        accumulators = {"int8_large": np.zeros((2, 3, replay.GROUP_COUNT))}
    with (run / "predictions.jsonl").open(encoding="utf-8") as manifest:
        for index, (member, line) in enumerate(zip(members, manifest, strict=True)):
            record = json.loads(line)
            image_id = member["image_id"]
            if record["image_id"] != image_id:
                raise ValueError(f"Prediction order differs at {image_id}: {run}")
            annotation = labels.read(member["annotation"])
            if sha256(annotation).hexdigest() != member["annotation_sha256"]:
                raise ValueError(f"Annotation changed: {image_id}")
            width, height = member["width"], member["height"]
            gt = replay.reference.parse_ground_truth(annotation.decode("utf-8-sig"), image_id)
            integral = replay.reference._ignore_integral(gt, width, height)
            positive, ignored = replay.prepare_targets(gt, width, height, integral)
            archive = run / record["path"]
            if group_scores:
                payload = archive.read_bytes()
                if len(payload) != record["bytes"] or sha256(payload).hexdigest() != record["sha256"]:
                    raise ValueError(f"Prediction archive changed: {image_id}")
                archive = io.BytesIO(payload)
            with np.load(archive, allow_pickle=False) as saved:
                if saved["target_ids"].tolist() != [target["target_id"] for target, _ in positive]:
                    raise ValueError(f"Annotated target IDs differ at {image_id}: {run}")
                boxes, anchors, offsets = saved["boxes"], saved["anchors"], saved["offsets"]
                if group_scores:
                    raw = saved["raw"]
                    if raw.shape != (len(inputs["arms"]), 14, 8400) or raw.dtype != np.float32:
                        raise ValueError(f"Unexpected raw output layout: {image_id}")
                    replay.accumulate_transfer(raw, slots, folds[index], accumulators)
                for arm, slot in slots.items():
                    region = slice(offsets[slot], offsets[slot + 1])
                    values = boxes[region]
                    entries[arm].append(replay.prepare_detections(
                        values, anchors[region], values[:, 4], positive, ignored, width, height, integral,
                    ))
    models = {row["arm"]: row for row in report["models"]}
    vectors = []
    for arm in ARMS:
        model = models[arm]
        items = entries[arm]
        point = replay.evaluate(items, [item.scores for item in items], [model["cutoff"]] * len(items),
                                tie_prefix=model["tie_prefix"])
        hits = np.concatenate(point.hits)
        if (len(hits) != report["eligible_targets"] or hits.sum() != model["hits"]
                or point.fp.sum() != model["fp"] or model["fp"] != report["fp32_budget"]
                or point.counts.sum() != model["detections"]):
            raise ValueError(f"Saved operating point did not reproduce: {run}, {arm}")
        vectors.append(hits)
    ref, base, g1 = vectors
    comp, = (row for row in report["comparisons"] if row["calibration_images"] == 512)
    if (np.count_nonzero(ref & ~base) != comp["fp32_hits_missed_by_baseline"]
            or np.count_nonzero(ref & ~base & g1) != comp["recovered"]
            or np.count_nonzero(ref & base & ~g1) != comp["collateral"]):
        raise ValueError(f"Saved 512-image gains and losses did not reproduce: {run}")
    floor_states = {}
    if diagnose:
        for arm in ("int8_large", "g1_large"):
            floor_states[arm] = floor_match_states(entries[arm])
    budget = report["fp32_budget"]
    budget_points = {}
    if fp_cost:
        for percent in EXTRA_FP_PERCENT:
            target_fp = budget * (100 + percent) // 100
            budget_points[percent] = {}
            for arm in ("int8_large", "g1_large"):
                items = entries[arm]
                _, point = replay.match_false_positives(items, [item.scores for item in items], target_fp)
                budget_points[percent][arm] = (int(point.fp.sum()), np.concatenate(point.hits))
    score_result = None
    if group_scores:
        score_result = compare_group_scores(entries["int8_large"], accumulators["int8_large"], folds, budget)
    target_counts = np.array([item.target_count for item in entries["fp32"]], dtype=np.int64)
    return RunResult(draw, budget, ref, base, g1, floor_states, budget_points, score_result, target_counts)


def print_counts(label, cohort, events):
    frequency = events.sum(axis=0)[cohort]
    counts = [np.count_nonzero(frequency >= threshold) for threshold in (1, 2, 3)]
    print(f"{label}　至少 1 轮 {counts[0]}，至少 2 轮 {counts[1]}，全部 3 轮 {counts[2]}")


def print_diagnosis(label, cohort, states):
    print(f"{label}（{np.count_nonzero(cohort)} 个目标）")
    selected = states[:, cohort]
    labels = ("无类别和位置均合格的候选框", "有合格候选框，但匹配时仍漏检", "放宽分数门槛后匹配成功")
    for code, description in enumerate(labels):
        outcome = selected == code
        per_draw = " / ".join(str(n) for n in outcome.sum(axis=1))
        print(f"  {description}：各轮 {per_draw}，三轮均如此 {outcome.all(axis=0).sum()}")
    mixed = (selected != selected[0]).any(axis=0).sum()
    print(f"  三轮表现不一致：{mixed}")


def print_fp_cost(runs, missed_all, rescued_all):
    budget = runs[0].budget
    print(f"误报成本：原预算 {budget:,}，分别复查纯 INT8 和 G1。")
    for percent in EXTRA_FP_PERCENT:
        target_fp = budget * (100 + percent) // 100
        print(f"误报预算增加 {percent}%：{target_fp:,}（较原预算增加 {target_fp - budget}）")
        base_masks = []
        for index, run in enumerate(runs, 1):
            points = run.budget_points[percent]
            base_fp, base_hits = points["int8_large"]
            g1_fp, g1_hits = points["g1_large"]
            if base_fp != target_fp or g1_fp != target_fp:
                print(f"  第 {index} 轮未精确配平：纯 INT8 误报 {base_fp}，G1 误报 {g1_fp}，跳过比较")
                continue
            base_masks.append(base_hits)
            base_total = int(base_hits.sum())
            print(f"  第 {index} 轮：两组实际误报均为 {base_fp:,}，纯 INT8 总检出 {base_total:,}"
                  f"（较原预算 {base_total - int(run.base.sum()):+d}），"
                  f"同误报下恢复 G1 后总检出变化 {int(g1_hits.sum()) - base_total:+d}")
        if len(base_masks) == len(runs):
            hit_all = np.logical_and.reduce(base_masks)
            print(f"  纯 INT8 三轮都检出：原先三轮都漏的 {missed_all.sum()} 个中有 "
                  f"{(missed_all & hit_all).sum()} 个，其中 G1 原先稳定找回的 {rescued_all.sum()} 个中有 "
                  f"{(rescued_all & hit_all).sum()} 个")


def print_group_scores(runs, missed_all, rescued_all):
    print("分组调分：按类别和检测层校正纯 INT8 分数，两组图像前缀交叉估计。")
    matched_masks = []
    for index, run in enumerate(runs, 1):
        result = run.group_scores
        fp_before, hits_before = result.fixed_before
        fp_after, hits_after = result.fixed_after
        print(f"  第 {index} 轮，固定门槛 0.25：误报 {fp_before:,} → {fp_after:,}，"
              f"总检出 {hits_before:,} → {hits_after:,}")
        if result.matched_fp != run.budget:
            print(f"    等误报比较跳过：实测 {result.matched_fp:,}，目标 {run.budget:,}")
            continue
        hits = result.matched_hits
        matched_masks.append(hits)
        delta = int(hits.sum()) - int(run.base.sum())
        net_ref = int((hits & run.ref).sum()) - int((run.base & run.ref).sum())
        print(f"    误报均为 {run.budget:,}：调分后总检出 {hits.sum():,}（较纯 INT8 原分数 {delta:+d}），"
              f"在 FP32 原先能检出的目标里净变化 {net_ref:+d}；"
              f"G1 原先稳定找回的 {rescued_all.sum()} 个中，此轮检出 {(hits & rescued_all).sum()} 个")
    if len(matched_masks) == len(runs):
        common = np.logical_and.reduce(matched_masks)
        print(f"  等误报下，调分后三轮都检出：原先三轮都漏的 {missed_all.sum()} 个中有 "
              f"{(common & missed_all).sum()} 个，其中 G1 原先稳定找回的 {rescued_all.sum()} 个中有 "
              f"{(common & rescued_all).sum()} 个")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3, metavar="RUN",
                        help="Full-run paths or bare folder names under artifacts/visdrone_mse_calibration_size")
    parser.add_argument("--diagnose", action="store_true",
                        help="Re-match all saved post-NMS boxes for repeatedly recovered, missed and lost targets")
    parser.add_argument("--fp-cost", action="store_true",
                        help="Compare INT8 and G1 at 1 and 5 percent extra false positives")
    parser.add_argument("--group-scores", action="store_true",
                        help="Test prefix-cross-fitted, class- and level-specific INT8 score offsets")
    parser.add_argument("--trace-boxes", action="store_true",
                        help="Trace persistent missing post-NMS candidates back to the raw predictions")
    args = parser.parse_args()
    task_path = replay.BUNDLE / "task.json"
    members = read_json(task_path)["members"]
    runs = []
    run_dirs = []
    with zipfile.ZipFile(replay.BUNDLE / "assets" / "testdev.zip") as labels:
        for run in args.runs:
            if len(run.parts) == 1 and not run.is_dir():
                run = replay.STAGE / "artifacts" / "visdrone_mse_calibration_size" / run
            print(f"核对 512 张校准组的已存预测：{run.name}", flush=True)
            run_dirs.append(run)
            runs.append(replay_run(run, task_path, members, labels, diagnose=args.diagnose or args.trace_boxes,
                                   fp_cost=args.fp_cost, group_scores=args.group_scores))
    budget, ref = runs[0].budget, runs[0].ref
    if len({row.draw for row in runs}) != 3:
        raise ValueError("The three calibration draws must differ")
    if any(row.budget != budget or not np.array_equal(row.ref, ref) for row in runs[1:]):
        raise ValueError("The FP32 budget or per-target FP32 hits differ across draws")
    base = np.stack([row.base for row in runs])
    g1 = np.stack([row.g1 for row in runs])
    gains, losses = ~base & g1, base & ~g1
    print(f"三轮已核对，每组误检均为 {budget:,}；按测试图和标注目标统计：")
    print_counts("FP32 检出的目标，恢复 G1 后找回", ref, gains)
    print_counts("FP32 检出的目标，恢复 G1 后丢失", ref, losses)
    print_counts("FP32 漏检的目标，恢复 G1 后找回", ~ref, gains)
    print_counts("FP32 漏检的目标，恢复 G1 后丢失", ~ref, losses)
    missed_all = ref & ~base.any(axis=0)
    print(f"FP32 检出、三轮纯 INT8 均漏检的目标共 {missed_all.sum()} 个。")
    print_counts("在这批目标中，恢复 G1 后找回", missed_all, gains)
    rescued_all = missed_all & g1.all(axis=0)
    if args.diagnose:
        print("离线诊断：对每张图重新匹配全部已保存的候选框，分数下限为归档时的 0.001。")
        print("以下结果使用放宽后的门槛，误报数可以高于原预算。")
        base_floor = np.stack([row.floor_states["int8_large"] for row in runs])
        g1_floor = np.stack([row.floor_states["g1_large"] for row in runs])
        print_diagnosis("三轮均被 G1 找回，在纯 INT8 中复查", rescued_all, base_floor)
        print_diagnosis("三轮均未被 G1 找回，在纯 INT8 中复查", missed_all & ~g1.any(axis=0), base_floor)
        print_diagnosis("三轮均因恢复 G1 而丢失，在 G1 中复查", losses.all(axis=0), g1_floor)
    if args.fp_cost:
        print_fp_cost(runs, missed_all, rescued_all)
    if args.group_scores:
        print_group_scores(runs, missed_all, rescued_all)
    if args.trace_boxes:
        from visdrone_raw_candidates import trace_targets

        if any(not np.array_equal(run.target_counts, runs[0].target_counts) for run in runs[1:]):
            raise ValueError("Per-image target counts differ between runs")
        gain_mask = rescued_all & np.logical_and.reduce([r.floor_states["int8_large"] == 0 for r in runs])
        loss_mask = losses.all(axis=0) & np.logical_and.reduce([r.floor_states["g1_large"] == 0 for r in runs])
        trace_targets(run_dirs, members, gain_mask, loss_mask, runs[0].target_counts)


if __name__ == "__main__":
    main()
