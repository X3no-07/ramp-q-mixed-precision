"""Matched negative-control experiment for G1 diagnostic pair selection."""
from pathlib import Path
from collections import defaultdict
from math import isfinite
import argparse
import hashlib
import json
import os
import sys
import gc
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (711, 712, 713)
MODELS = ("yolov8n", "yolo11n")
GATE = 25
IOU_CALIPER = .15
GAP_CALIPER = .05
ARMS = ("matched_no_g1", "matched_g1")
STEPS = 256

def assign(edges):
    """Deterministic maximum-cardinality matching; sorted best local edges first."""
    right = {}
    def add(left, seen):
        for score, key, row in sorted(edges[left], key=lambda x: (x[0], x[1])):
            if key in seen:
                continue
            seen.add(key)
            if key not in right or add(right[key][0], seen):
                right[key] = (left, row)
                return True
        return False
    for left in sorted(edges, key=lambda k: (len(edges[k]), k)):
        add(left, set())
    return dict(sorted(right.values(), key=lambda x: x[0]))

def toy_test():
    result = assign({"a": [(0, "x", 1), (1, "y", 2)], "b": [(0, "x", 3)]})
    assert result == {"a": 2, "b": 3}, result
    assert assign({"a": [], "b": [(0, "x", 3)]}) == {"b": 3}
    print("MATCHER_TEST_PASS", flush=True)

def init(v2):
    global torch, box_iou, screen, r, train, install, training_sample, TrainingConv, ranking_loss
    sys.path.insert(0, str(v2))
    import torch
    from torchvision.ops import box_iou
    import screen
    import train_compare as train
    from qat_smoke_yolo import install, training_sample
    from qat_core import TrainingConv, ranking_loss
    r = screen.r
    r.OUTPUT = ROOT
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (v2 / "qat_smoke_exit.txt").read_text().strip() != "0":
        raise RuntimeError("Prior smoke check did not pass")

def log(s):
    print(s, flush=True)
    with (ROOT / "progress.log").open("a", encoding="utf-8") as f:
        f.write(s + "\n")

def raw_boxes(z, info):
    ratio, left, top, w, h = info
    q = z[0].T
    xy = torch.cat((q[:, :2]-q[:, 2:4]/2, q[:, :2]+q[:, 2:4]/2), 1)
    xy[:, [0, 2]] = ((xy[:, [0, 2]]-left)/ratio).clamp(0, w)
    xy[:, [1, 3]] = ((xy[:, [1, 3]]-top)/ratio).clamp(0, h)
    return xy

def hits(z, info, gt, cut):
    det = screen.decode(z, info)
    edges = r.fit.raw_edges(gt, det)
    mask, _ = r.outcome([det[:, 4]], [edges], [(None, gt)], cut)
    return det, mask

def negative_valid(n, q, qk, xy, io, det, cut):
    if float(io[n].max()) >= .1 or float(q[n]) < cut or not len(det):
        return False
    arr = torch.as_tensor(det, device=q.device, dtype=q.dtype)
    return bool((((xy[n,None,:]-arr[:,:4]).abs().amax(-1)<1e-3) &
                 ((q[n]-arr[:,4]).abs()<1e-6) & (qk[n]==arr[:,5])).any())

@__import__("contextlib").contextmanager
def float_early(wrappers):
    early = [m for m in wrappers if m.name in r.G1]
    if not early or not all(m.enabled for m in wrappers):
        raise RuntimeError("Incorrect active wrappers")
    for m in early:
        m.enabled = False
    try:
        yield
    finally:
        for m in early:
            m.enabled = True

def replay_qualifies(a, b, info, gt, j, q, qk, fc, fk, io, cut, min_donor_score=None):
    target = gt[j].class_id
    min_donor_score = cut if min_donor_score is None else min_donor_score
    ix = torch.where((io[:, j]>=.5)&(qk==target)&(fk==target)&(q<cut)&(fc>=min_donor_score))[0]
    # All eligible anchors, not only the original top-16 cap.
    for t in ix.tolist():
        z = a.clone()
        z[0, 4:, t] = b[0, 4:, t]
        _, mask = hits(z, info, gt, cut)
        if mask[j]:
            return True
    return False

def bank(v2, name):
    bysha, stable, source = train.prerequisites(name)
    frozen = r.read(source / "screen_results.json")["models"][name]
    cut_fp = frozen["fp32"]["cut"]
    cuts = [frozen["draws"][str(i)]["points"]["base"]["cut"] for i in (0,1)]
    summary = dict(model=name, original_tagged_images=len(stable), original_tagged_pairs=sum(map(len,stable.values())),
                   iou_caliper=IOU_CALIPER, gap_caliper=GAP_CALIPER, floor_images=GATE, preserved_negative="identical draw-0 anchor",
                   eligible_small_original_pixel_area_max=1024, draws=[0,1])
    clean = r.load_detector(name)
    quant = [r.install_quant(clean,name,i) for i in (0,1)]
    all_tagged = {v["annotation"] for v in r.read(source / "pairs.json") if v["model"] == name}
    bank = {}
    counts = defaultdict(int)
    feature_deltas = []
    with torch.inference_mode():
        for h in sorted(stable):
            row = bysha[h]
            (_, gt), = r.image_info([row])
            index = {t.target_id: j for j, t in enumerate(gt)}
            if len(index) != len(gt):
                raise RuntimeError("Duplicate annotation identity")
            x,img,ratio,l,t = r.q.gate0.image_tensor(Path(row["path"]),640,r.DEVICE)
            info = (ratio,l,t,img.shape[1],img.shape[0])
            g = torch.tensor([t.box for t in gt],device=x.device,dtype=x.dtype)
            _, fp = hits(screen.raw(clean,x),info,gt,cut_fp)
            scratch = []
            for i,(m,wr,rr) in enumerate(quant):
                r.set_ranges(wr,rr["mse"],[1.]*len(r.G1))
                a = screen.raw(m,x)
                with float_early(wr):
                    b = screen.raw(m,x)
                det, base_mask = hits(a,info,gt,cuts[i])
                xy = raw_boxes(a,info)
                io = box_iou(xy,g)
                q,qk = a[0,4:,:].T.max(1)
                fc,fk = b[0,4:,:].T.max(1)
                scratch.append((a,b,det,base_mask,xy,io,q,qk,fc,fk))
            a,b,det,mask,xy,io,q,qk,fc,fk = scratch[0]
            opts = defaultdict(list)
            failed_cache = {}
            for item in stable[h]:
                j = index[item["annotation"]]
                p,n = item["positive"],item["negative"]
                cls = gt[j].class_id
                if (not fp[j] or mask[j] or not r.small(gt[j]) or int(qk[p]) != cls or
                    not negative_valid(n,q,qk,xy,io,det,cuts[0]) or not (float(q[p])<cuts[0]) or
                    abs(float(q[p])-item["base_positive"])>1e-5 or abs(float(q[n])-item["base_negative"])>1e-5):
                    raise RuntimeError("Original pair no longer replays")
                ds = float(q[n]-q[p])
                for k,label in enumerate(gt):
                    if k==j or label.target_id in all_tagged or label.class_id!=cls or not r.small(label):
                        continue
                    if not fp[k] or any(s[3][k] for s in scratch):
                        continue
                    counts["same_class_visible_small_miss"]+=1
                    v = torch.where((io[:,k]>=.5)&(qk==cls)&(q<cuts[0])&
                           ((io[:,k]-io[p,j]).abs()<=IOU_CALIPER)&((q-q[p]).abs()<=GAP_CALIPER))[0]
                    if not len(v):
                        continue
                    _,_,_,_,_,io1,q1,qk1,_,_=scratch[1]
                    if not bool(((io1[:,k]>=.5)&(q1<cuts[1])&(qk1==cls)).any()):
                        continue
                    counts["caliper_matched_eligible"]+=1
                    if k not in failed_cache:
                        failed_cache[k]=not any(replay_qualifies(ss[0],ss[1],info,gt,k,ss[6],ss[7],ss[8],ss[9],ss[5],cuts[i]) for i,ss in enumerate(scratch))
                    if not failed_cache[k]:
                        continue
                    vals=torch.stack(((io[v,k]-io[p,j]).abs()/IOU_CALIPER,(q[v]-q[p]).abs()/GAP_CALIPER)).sum(0)
                    pick=int(vals.argmin())
                    cand=int(v[pick])
                    delta = [float(io[cand,k]-io[p,j]), float(q[n]-q[cand])-ds]
                    opts[item["annotation"]].append((float(vals[pick]),label.target_id,
                        {"g1":[0,p,cls,n,int(qk[n])],"no_g1":[0,cand,cls,n,int(qk[n])],"delta":delta}))
            matched=assign(opts)
            if matched:
                bank[h]=list(matched.values())
                feature_deltas.extend(m["delta"] for m in matched.values())
    summary.update(counts)
    summary.update(matched_images=len(bank),matched_pairs=sum(map(len,bank.values())),
                   pass_coverage=len(bank)>=GATE)
    if feature_deltas:
        v=np.abs(np.asarray(feature_deltas))
        summary.update(mean_abs_iou_gap=float(v[:,0].mean()),mean_abs_score_gap_delta=float(v[:,1].mean()),
                       max_abs_iou_gap=float(v[:,0].max()),max_abs_score_gap_delta=float(v[:,1].max()))
    out=ROOT/name
    out.mkdir(exist_ok=True)
    r.write(out/"coverage.json",summary)
    r.write(out/"pair_bank.local.json",bank)
    log("COVERAGE "+json.dumps(summary,ensure_ascii=False))
    return summary

def training(v2,name):
    out=ROOT/name
    bysha, old, _ = train.prerequisites(name)
    bank=r.read(out/"pair_bank.local.json")
    if len(bank)<GATE or not r.read(out/"coverage.json")["pass_coverage"]:
        raise RuntimeError("Matched-bank coverage gate not satisfied")
    complete=set(old)==set(bank) and all(len(old[h])==len(bank[h]) for h in bank)
    seq_reference={}
    for seed in SEEDS:
        seq=train.sequence(seed,bysha,bank)
        seq_reference[seed]=dict(hash=train.digest(seq),total_pairs=sum(len(bank.get(h,[])) for h in seq))
    r.write(out/"training_plan.json",dict(schedule=seq_reference,original_schedule_and_pair_count_preserved=complete,
             rank_weight=train.RANK_WEIGHT,lr=train.LR,training_steps=STEPS))
    clean=r.load_detector(name)
    for seed in SEEDS:
        seq=train.sequence(seed,bysha,bank)
        for arm in ARMS:
            path=out/f"{seed}_{arm}.pt"
            if path.exists():
                assert r.read(path.with_suffix(".json"))["schedule"]==seq_reference[seed]
                continue
            torch.manual_seed(seed)
            q=install(clean,name,0)
            q.train()
            for n,m in q.named_modules():
                if isinstance(m,TrainingConv) and ".dfl." in n:
                    m.original.requires_grad_(False)
            opt=torch.optim.SGD((p for p in q.parameters() if p.requires_grad),lr=train.LR,momentum=.9)
            total_pairs=0
            for i,h in enumerate(seq,1):
                batch=training_sample(bysha[h])
                kw="g1" if arm=="matched_g1" else "no_g1"
                pairs=[z[kw] for z in bank.get(h,[])]
                pred=q(batch["img"])
                loss=q.loss(batch,pred)[0].sum()
                if pairs:
                    loss=loss+train.RANK_WEIGHT*ranking_loss(pred["scores"],torch.tensor(pairs,device=r.DEVICE,dtype=torch.long))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(),10,error_if_nonfinite=True)
                opt.step()
                total_pairs+=len(pairs)
                if i in (1,64,128,192,STEPS):
                    log(f"TRAIN {name} {seed} {arm} {i}/{STEPS} pairs={total_pairs}")
            assert total_pairs==seq_reference[seed]["total_pairs"]
            r.write(path.with_suffix(".json"),dict(schedule=seq_reference[seed],seed=seed,arm=arm))
            train.save_weights(path,q)
            del q,opt

def evaluate(v2,name):
    out=ROOT/name
    keys=[f"{seed}_{arm}" for seed in SEEDS for arm in ARMS]
    manifests=[r.read((out/k).with_suffix(".json")) for k in keys]
    for a,b in zip(manifests[::2],manifests[1::2],strict=True):
        assert a["schedule"]==b["schedule"]
    roles=r.load_roles()
    clean=r.load_detector(name)
    test=roles["test"]
    tm=r.image_info(test)
    n=len(tm)
    off=np.cumsum([0]+[len(g) for _,g in tm])
    small=np.array([r.small(g) for _,gts in tm for g in gts],dtype=bool)
    for k in keys:
        p=out/f"{k}.pt"
        q=install(clean,name,0)
        q.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
        r.infer(q,test,out/"predictions"/k,f"INFER {name} {k}")
        del q
    cap=4*n
    common=np.arange(cap+1)
    def data(k):
        return r.curve_predictions(r.read_predictions(out/"predictions"/k,n),tm)
    for k in keys:
        s,e,c=data(k)
        common=np.intersect1d(common,np.unique(c.fp[c.fp<=cap]),assume_unique=True)
        del s,e,c
        gc.collect()
    target=int(common.max())
    if target<.99*cap:
        raise RuntimeError("Common false-positive count is too far from main operating point")
    rng=np.random.default_rng(713913)
    weights=np.vstack((np.ones(n,dtype=np.int16),rng.multinomial(n,np.full(n,1./n),size=1000).astype(np.int16)))
    boots,masks,pts={},{},{}
    for k in keys:
        s,e,c=data(k)
        cut,_,fp=c.point(target)
        assert fp==target
        pt,mask=r.evaluate_at(c,s,e,tm,4,cut)
        sm=int((mask&small).sum())
        assert pt["fp"]==target
        pts[k]=dict(**pt,small=sm,non_small=pt["hits"]-sm)
        boots[k]=r.verify_one_hot_bootstrap(c,s,e,small,off,weights,target,pt["hits"],sm)
        masks[k]=mask
        del s,e,c
        gc.collect()
    rows=[]
    for seed in SEEDS:
        a,b=(f"{seed}_{arm}" for arm in ARMS)
        x,y=masks[a],masks[b]
        rows.append(dict(seed=seed,small_delta=pts[b]["small"]-pts[a]["small"],all_delta=pts[b]["hits"]-pts[a]["hits"],
                         non_small_delta=pts[b]["non_small"]-pts[a]["non_small"],
                         small_new_hits=int((~x&y&small).sum()),small_new_misses=int((x&~y&small).sum()),
                         non_small_new_hits=int((~x&y&~small).sum()),non_small_new_misses=int((x&~y&~small).sum())))
    diffs=np.mean([boots[f"{seed}_matched_g1"]-boots[f"{seed}_matched_no_g1"] for seed in SEEDS],axis=0)
    sci=np.quantile(diffs[:,1],[.025,.975]).tolist()
    result=dict(model=name,images=n,annotations=int(off[-1]),small_annotations=int(small.sum()),fp_cap=cap,strict_common_fp=target,
                results=pts,comparisons=rows,small_mean_seed_image_bootstrap_ci95=sci,
                clears_small_effect_gate=bool(sci[0]>0 and all(z["small_delta"]>0 for z in rows)))
    r.write(out/"matched_evaluation.json",result)
    log("EVAL_COMPLETE "+json.dumps(result))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["selftest","coverage","train","eval"])
    p.add_argument("--prior",type=Path,default=None)
    p.add_argument("--model",choices=MODELS)
    a=p.parse_args()
    toy_test()
    if a.phase=="selftest":
        return
    if not a.prior or not a.model:
        p.error("--prior and --model are required")
    init(a.prior)
    {"coverage":bank,"train":training,"eval":evaluate}[a.phase](a.prior,a.model)
if __name__=="__main__":
    main()