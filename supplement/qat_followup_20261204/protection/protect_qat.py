"""Prespecified non-small-target protection factorial, for the v2 RAMP-Q harness."""
import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CUT = .25
IOU = .50
MARGIN_LOGIT = .10
LOSS_WEIGHT = .20
BUDGET = 4
MIN_TRAIN_IMAGES = 25
ARMS = ('ordinary_qat', 'ordinary_protected', 'diagnostic_rank_qat', 'diagnostic_protected')
PROTECTED = ('ordinary_protected', 'diagnostic_protected')


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def intersect_teachers(teachers):
    """Exactly the same target/anchor/class in all teachers, weakest teacher score."""
    return {key: min(t[key] for t in teachers)
            for key in sorted(set.intersection(*(set(t) for t in teachers)))}


def protection_loss(scores, bank_rows):
    """Cap only downward logit drift, on selected positive foreground anchors."""
    if not bank_rows:
        return scores.new_zeros(())
    import torch
    idx = torch.as_tensor([x[1] for x in bank_rows], device=scores.device)
    cls = torch.as_tensor([x[2] for x in bank_rows], device=scores.device)
    floor = scores.new_tensor([x[3] for x in bank_rows]).logit() - MARGIN_LOGIT
    return (floor - scores[0, cls, idx]).clamp_min(0).square().mean()


def attainable_common(arrays, cap):
    common = np.arange(cap + 1)
    for a in arrays:
        a = np.asarray(a)
        common = np.intersect1d(common, np.unique(a[a <= cap]), assume_unique=True)
    if not len(common) or int(common[-1]) <= 0:
        raise ValueError('No positive common unsplit-tie workpoint')
    return int(common[-1])


def count_change(a, b, eligible):
    a, b, eligible = [np.asarray(x, dtype=bool) for x in (a, b, eligible)]
    gained = int(np.count_nonzero(a & ~b & eligible))
    lost = int(np.count_nonzero(~a & b & eligible))
    return dict(gained=gained, lost=lost, net=gained-lost)


def modules(base, out):
    # Keep the original harness and its data read-only, with all writes redirected.
    sys.path.insert(0, str(base))
    old = importlib.import_module('train_compare')
    old.screen.r.OUTPUT = out
    return old


def schedules(old, model):
    bysha, pairs, source = old.prerequisites(model)
    if source != old.HERE / 'expansion':
        raise ValueError('Protection requires the archived training-partition schedule')
    if any(row['split'] != 'train' for row in bysha.values()):
        raise ValueError('Any non-training image in the source is forbidden')
    seqs = {s: old.sequence(s, bysha, pairs) for s in old.SEEDS}
    base = old.HERE / 'training' / model
    fingerprints = {}
    for seed, seq in seqs.items():
        for arm in ('ordinary_qat', 'diagnostic_rank_qat'):
            path = base / f'{seed}_{arm}.pt'
            manifest = old.r.read(path.with_suffix('.json'))
            expected = (sum(len(pairs.get(h, [])) for h in seq)
                        if arm == 'diagnostic_rank_qat' else 0)
            if (manifest['input_schedule_sha256'] != old.digest(seq)
                    or manifest['pairs_seen'] != expected
                    or manifest['seed'] != seed or manifest['arm'] != arm):
                raise ValueError('Archived schedule or pair counts did not reproduce')
            fingerprints[path.name] = file_hash(path)
    return bysha, pairs, seqs, fingerprints


def retained_unique_anchors(old, z, info, gt):
    """Mine a retained anchor only if it unambiguously supports one hit."""
    import torch
    from torchvision.ops import box_iou
    if not gt:
        return {}
    ratio, left, top, w, h = info
    raw = z[0].T
    xy = torch.cat((raw[:, :2]-raw[:, 2:4]/2, raw[:, :2]+raw[:, 2:4]/2), 1)
    xy[:, [0, 2]] = ((xy[:, [0, 2]]-left)/ratio).clamp(0, w)
    xy[:, [1, 3]] = ((xy[:, [1, 3]]-top)/ratio).clamp(0, h)
    s, k = raw[:, 4:].max(1)
    kept = old.screen.decode(z, info)
    kept = kept[kept[:, 4] >= CUT]
    if not len(kept):
        return {}
    hits, _ = old.r.outcome([kept[:, 4]], [old.r.fit.raw_edges(gt, kept)], [(None, gt)], CUT)
    gtxy = raw.new_tensor([g.box for g in gt])
    gtk = torch.tensor([g.class_id for g in gt], device=raw.device)
    idx = torch.where(s >= CUT)[0]
    bb = raw.new_tensor(kept)
    # Already-NMS-kept in original xyxy/score/class coordinate convention.
    correspond = (((xy[idx, None, :] - bb[None, :, :4]).abs().amax(-1) < 1e-3)
                  & ((s[idx, None] - bb[None, :, 4]).abs() < 1e-6)
                  & (k[idx, None] == bb[None, :, 5]))
    anchors = idx[(correspond.sum(1) == 1) &
                  (correspond & (correspond.sum(0) == 1)[None]).any(1)]
    qual = (box_iou(xy[anchors], gtxy) >= IOU) & (k[anchors, None] == gtk[None, :])
    ans = {}
    for i, j in torch.nonzero(qual & (qual.sum(1) == 1)[:, None]).tolist():
        if not hits[j] or old.r.small(gt[j]):
            continue
        anchor = int(anchors[i])
        ans[(j, anchor, int(k[anchor]))] = float(s[anchor])
    return ans


def make_bank(old, model, out, plan):
    import torch
    bysha, pairs, seqs, fingerprints = plan
    selected = sorted({x for seq in seqs.values() for x in seq})
    path = out / 'protection_bank.json'
    source_name = {'checkpoints': fingerprints, 'schedules': {str(k):old.digest(v) for k,v in seqs.items()},
                   'source_files': {p.name:file_hash(p) for p in
                       [Path(__file__),*[old.HERE / n for n in ('train_compare.py','screen.py','qat_smoke_yolo.py','qat_core.py')]]},
                   'cut': CUT, 'iou': IOU, 'margin_logit': MARGIN_LOGIT, 'loss_weight': LOSS_WEIGHT,
                   'eligible_training_images': len(selected)}
    if path.exists():
        prior = old.r.read(path)
        if prior['lock'] != source_name:
            raise ValueError('Existing protection bank provenance differs')
        return prior['bank']
    rows = [bysha[h] for h in selected]
    meta = old.r.image_info(rows)
    clean = old.r.load_detector(model)
    teachers = [load_model(old, clean, model, old.HERE/'training'/model/f'{seed}_ordinary_qat.pt')
                for seed in old.SEEDS]
    bank = {}
    with torch.inference_mode():
        for i, (h, row, (_, gt)) in enumerate(zip(selected, rows, meta, strict=True), 1):
            x, image, scale, left, top = old.r.q.gate0.image_tensor(Path(row['path']), 640, old.r.DEVICE)
            info = (scale, left, top, image.shape[1], image.shape[0])
            common = intersect_teachers([retained_unique_anchors(old, old.screen.raw(teacher, x), info, gt)
                                         for teacher in teachers])
            # At most one anchor for each positive target. Prefer strongest weakest teacher; tie low anchor.
            best = {}
            for key, score in sorted(common.items(), key=lambda z: (-z[1], z[0])):
                best.setdefault(key[0], [*key, score])
            if best:
                bank[h] = list(best.values())
            if i % 50 == 0:
                print(f'PROTECTION_BANK {model} {i}/{len(selected)} stable_images={len(bank)}', flush=True)
    if len(bank) < MIN_TRAIN_IMAGES or min(sum(any(h in bank for h in [a]) for a in seq) for seq in seqs.values()) < MIN_TRAIN_IMAGES:
        raise ValueError(f'Insufficient predeclared protection coverage: {len(bank)} images')
    assert set(bank) <= set(selected) and all(bysha[h]['split'] == 'train' for h in bank)
    old.r.write(path, {'lock': source_name, 'bank':bank})
    print(f'PROTECTION_BANK_READY {model} stable_images={len(bank)} targets={sum(map(len,bank.values()))}', flush=True)
    return bank


def load_model(old, clean, model, path):
    import torch
    net = old.install(clean, model, 0)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return net.eval()


def train(old, model, out, plan, bank):
    import torch
    bysha, pairs, seqs, _ = plan
    clean = old.r.load_detector(model)
    lock = file_hash(out/'protection_bank.json')
    for seed, seq in seqs.items():
        for arm in PROTECTED:
            dest = out/f'{seed}_{arm}.pt'
            record = dest.with_suffix('.json')
            if dest.exists() or record.exists():
                if not dest.is_file() or not record.is_file():
                    raise ValueError(f'Partial protected checkpoint: {dest.name}')
                d = old.r.read(record)
                if (d['bank_sha256'] != lock or d['checkpoint_sha256'] != file_hash(dest)
                        or d['input_schedule_sha256'] != old.digest(seq)):
                    raise ValueError('Archive provenance mismatch')
                continue
            torch.manual_seed(seed)
            net = old.install(clean, model, 0)
            net.train()
            for n, layer in net.named_modules():
                if isinstance(layer, old.TrainingConv) and '.dfl.' in n:
                    layer.original.requires_grad_(False)
            optim = torch.optim.SGD((p for p in net.parameters() if p.requires_grad), lr=old.LR, momentum=.9)
            seen = used = active = 0
            print(f'PROTECTION_TRAIN_START {model} {seed} {arm}', flush=True)
            for i, h in enumerate(seq, 1):
                b = old.training_sample(bysha[h])
                pair = old.arm_pairs('diagnostic_rank_qat',h,pairs,{}) if arm=='diagnostic_protected' else []
                pred = net(b['img'])
                total, _ = net.loss(b, pred)
                scores = pred['scores']
                rank = old.ranking_loss(scores,torch.tensor(pair,device=scores.device,dtype=torch.long).reshape(-1,5)) if pair else scores.new_zeros(())
                ploss = protection_loss(scores, bank.get(h, []))
                loss = total.sum() + old.RANK_WEIGHT * rank + LOSS_WEIGHT * ploss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training objective')
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
                optim.step()
                seen += len(pair)
                used += len(bank.get(h, []))
                active += float(ploss.detach()) > 0
                if i in (1,64,128,192,old.STEPS):
                    print(f'PROTECTION_TRAIN {model} {seed} {arm} {i}/{old.STEPS} active_steps={active}', flush=True)
            if active == 0 or used == 0:
                raise RuntimeError('Protection term never active; do not substitute a null arm')
            if seen != (sum(len(pairs.get(h, [])) for h in seq) if arm=='diagnostic_protected' else 0):
                raise RuntimeError('Rank exposure differed from its original counterpart')
            old.save_weights(dest,net)
            old.r.write(record, {'seed':seed,'arm':arm,'bank_sha256':lock,'checkpoint_sha256':file_hash(dest),
                'pairs_seen':seen,'protected_targets_seen':used,'protection_active_steps':active,
                'input_schedule_sha256':old.digest(seq)})
            print(f'PROTECTION_TRAIN_SAVED {model} {seed} {arm}', flush=True)
            del net, optim


def compare_from_masks(masks, seeds, small, stable):
    groups={'small':small,'non_small':~small,'all':np.ones_like(small), 'stable_non_small':stable}
    pairs={'ordinary_protection':('ordinary_protected','ordinary_qat'),
           'diagnostic_protection':('diagnostic_protected','diagnostic_rank_qat'),
           'protected_diagnostic_vs_ordinary':('diagnostic_protected','ordinary_qat'),
           'diagnostic_vs_ordinary':('diagnostic_rank_qat','ordinary_qat')}
    output={}
    for seed in seeds:
        row = {label:{group:count_change(masks[seed,a],masks[seed,b],subset)
                      for group,subset in groups.items()} for label,(a,b) in pairs.items()}
        row['interaction_net']={group:row['diagnostic_protection'][group]['net']-
            row['ordinary_protection'][group]['net'] for group in groups}
        output[str(seed)]=row
    return output


def evaluate(old, model, out):
    # No holdout contents read until every factorial arm is frozen.
    import torch
    plan = schedules(old, model)
    lock = file_hash(out/'protection_bank.json')
    historical = old.HERE / 'training' / model
    weights = {}
    for s in old.SEEDS:
        for a in ARMS:
            path = (out if a in PROTECTED else historical)/f'{s}_{a}.pt'
            if not path.is_file():
                raise ValueError('All factorial arms required before held-out access')
            if a in PROTECTED:
                d = old.r.read(path.with_suffix('.json'))
                if (d['checkpoint_sha256']!=file_hash(path) or d['bank_sha256']!=lock
                        or d['input_schedule_sha256']!=old.digest(plan[2][s])):
                    raise ValueError('Protected checkpoint provenance mismatch')
            weights[s,a]=path
    test = old.r.load_roles()['test']
    meta = old.r.image_info(test)
    n = len(meta)
    cap=BUDGET*n
    paths = {}
    clean = old.r.load_detector(model)
    for (s,a),path in weights.items():
        key=f'{s}_{a}_test'
        pred=(out/'predictions'/f'{key}_{file_hash(path)[:12]}' if a in PROTECTED
              else old.HERE/'eval_predictions'/model/key)
        if a in PROTECTED:
            net = load_model(old,clean,model,path)
            old.r.infer(net,test,pred,f'PROTECTION_TEST {model} {key}')
            del net
        paths[s,a]=pred
    del clean
    def data(x):
        return old.r.curve_predictions(old.r.read_predictions(paths[x],n),meta)
    def curves():
        for x in paths:
            s,e,c = data(x)
            yield c.fp[c.fp<=cap].copy()
            del s,e,c
            gc.collect()
    fp=attainable_common(curves(),cap)
    masks={}
    points={}
    for x in paths:
        s,e,c=data(x)
        cut,_,f=c.point(fp)
        if cut is None or f != fp:
            raise RuntimeError('Budget replay mismatch')
        point,mask=old.r.evaluate_at(c,s,e,meta,BUDGET,cut)
        if point['fp']!=fp:
            raise RuntimeError('FP are not exactly equal')
        points[x]=point
        masks[x]=np.asarray(mask,dtype=bool)
        del s,e,c,mask
        gc.collect()
    small=np.asarray([old.r.small(g) for _,gs in meta for g in gs], dtype=bool)
    stable=(~small)&np.logical_and.reduce([masks[s,'ordinary_qat'] for s in old.SEEDS])
    agg = {f'{s}_{a}':{**points[s,a],'small_hits':int((masks[s,a]&small).sum()),
           'non_small_hits':int((masks[s,a]&~small).sum())} for s,a in paths}
    comparison=compare_from_masks(masks,old.SEEDS,small,stable)
    result={'scope':'Simulated W8A8; existing internal held-out set; no device testing',
            'model':model,'images':n,'small_targets':int(small.sum()),'all_targets':len(small),
            'stable_non_small_description':'Held-out subset detected by each ordinary QAT seed, descriptive only',
            'stable_non_small_targets':int(stable.sum()),'nominal_fp':cap,'exact_equal_fp':fp,
            'no_ties_split':True,'main_results':agg,'paired_deltas':comparison}
    validate = [comparison[str(s)] for s in old.SEEDS]
    result['joint_gate_each_seed']=all(z['diagnostic_protection']['non_small']['net']>0 and
        z['protected_diagnostic_vs_ordinary']['small']['net']>0 and
        z['protected_diagnostic_vs_ordinary']['all']['net']>=0 and
        z['diagnostic_protection']['small']['net']>=0 for z in validate)
    bank=old.r.read(out/'protection_bank.json')['bank']
    result['training_bank_aggregate']={'images':len(bank),'targets':sum(map(len,bank.values())),
                                      'weight':LOSS_WEIGHT,'threshold':CUT,'margin_logit':MARGIN_LOGIT}
    old.r.write(out/'protection_results_public.json',result)
    print(f'PROTECTION_EVAL_DONE {model} exact_fp={fp} joint_gate={result["joint_gate_each_seed"]}',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('audit','bank','train','evaluate'))
    p.add_argument('model',choices=('yolov8n','yolo11n'))
    p.add_argument('--source', type=Path, required=True)
    a=p.parse_args()
    out=HERE/a.model
    out.mkdir(exist_ok=True)
    old=modules(a.source.resolve(),out)
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    plan=schedules(old,a.model)
    print(f'PROTECTION_SCHEDULE_OK {a.model} seeds={len(plan[2])}',flush=True)
    if a.mode=='audit': return
    if a.mode=='bank':
        make_bank(old,a.model,out,plan)
    elif a.mode=='train':
        if not (out/'protection_bank.json').exists():
            raise ValueError('Run bank mode first and verify coverage before training')
        bank=make_bank(old,a.model,out,plan)
        train(old,a.model,out,plan,bank)
    elif a.mode=='evaluate':
        evaluate(old,a.model,out)


if __name__=='__main__':
    main()