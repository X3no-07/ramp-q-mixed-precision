"""Frozen COCO W8A8 diagnostic-pair replication (historical generic control, not strict matching)."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
import zipfile

import numpy as np
import torch
from torchvision.ops import batched_nms,box_iou
from ultralytics import YOLO
from coco_adapter import CocoTrain,checked_raw,collect_scales,install_simulation

MODELS=("yolov8n","yolo11n")
SEEDS=(711,712,713)
ARMS=("ordinary_qat","generic_rank_qat","diagnostic_rank_qat")
G1=("model.0.conv","model.1.conv","model.2.cv1.conv","model.2.cv2.conv",
    "model.2.m.0.cv1.conv","model.2.m.0.cv2.conv")
FLOOR=.001
NMS=.60
DETCAP=300
BUDGETS=(2,4,6)
MIN_SUPPORT=25
RANK_WEIGHT=.20
SIZE=640

def store(p,value):
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)

def load(p):return json.loads(p.read_text(encoding="utf-8"))
def boxes(a,inf):
    s,l,t,w,h=inf
    x=torch.cat((a[:,:2]-a[:,2:4]/2,a[:,:2]+a[:,2:4]/2),1)
    x[:,[0,2]]=((x[:,[0,2]]-l)/s).clamp(0,w)
    x[:,[1,3]]=((x[:,[1,3]]-t)/s).clamp(0,h)
    return x

def decode(z,inf):
    x=z[0].T
    conf,cls=x[:,4:].max(-1)
    cand=torch.where(conf>=FLOOR)[0]
    r=boxes(x,inf)
    j=cand[batched_nms(r[cand],conf[cand],cls[cand],NMS)[:DETCAP]]
    return r[j].cpu().numpy(),conf[j].cpu().numpy(),cls[j].cpu().numpy(),j.cpu().numpy()

def overlap(a,b,denom_a=False):
    a,b=np.asarray(a,dtype=np.float32).reshape(-1,4),np.asarray(b,dtype=np.float32).reshape(-1,4)
    ij=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    ix=ij[...,0]*ij[...,1]
    aa=np.prod(np.maximum(0,a[:,2:]-a[:,:2]),axis=-1)
    bb=np.prod(np.maximum(0,b[:,2:]-b[:,:2]),axis=-1)
    den=aa[:,None] if denom_a else aa[:,None]+bb[None,:]-ix
    return np.divide(ix,den,out=np.zeros_like(ix),where=den>0)

def matching(det,gt):
    xy,score,cl,anchor=det
    gt=tuple(gt)
    iid=overlap(xy,[g.box for g in gt])
    iod=overlap(xy,[g.box for g in gt],True)
    cat=np.asarray([g.class_id for g in gt],int)
    crowd=np.asarray([g.crowd for g in gt],bool)
    small=np.asarray([g.original_box_area<=1024 for g in gt],bool)
    seen=np.zeros(len(gt),bool)
    rows=[]
    for i,(s,k) in enumerate(zip(score,cl)):
        aligned=cat==k
        opts=np.flatnonzero((iid[i]>=.5)&aligned&~crowd&~seen)
        if len(opts):
            j=opts[iid[i,opts].argmax()]
            seen[j]=True
            rows.append((float(s),1,int(small[j]),j,int(anchor[i])))
        elif not np.any((iod[i]>=.5)&aligned&crowd):
            rows.append((float(s),0,0,-1,int(anchor[i])))
    return rows

def table(histories):
    v=np.asarray([r[:3] for a in histories for r in a],dtype=np.float64).reshape(-1,3)
    if not len(v):
        return np.array([1.000001]),np.zeros(1,int),np.zeros(1,int),np.zeros(1,int)
    v=v[np.argsort(-v[:,0],kind="stable")]
    scores,tps,stps=v.T
    ids=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(v)-1]
    return (np.r_[1.000001,scores[ids]],np.r_[0,np.cumsum(1-tps)[ids]].astype(int),
            np.r_[0,np.cumsum(tps)[ids]].astype(int),np.r_[0,np.cumsum(stps)[ids]].astype(int))

def cut_idx(curve,cap):
    if curve[1][-1]<cap:
        raise ValueError(f"prediction floor/cap did not cover requested FP total {cap}")
    idx=np.flatnonzero(curve[1]<=cap)
    return int(idx[-1])

def at(curve,i):
    return dict(zip(("cut","fp","hits","small_hits"),[float(curve[0][i]),*(int(x[i]) for x in curve[1:])]))

def by_fp(curve,count):
    ix=np.flatnonzero(curve[1]==count)
    if not len(ix):raise ValueError("wrong common count")
    return at(curve,int(ix[-1]))

def hit_set(events,cut):
    return {j for s,tp,_,j,_ in events if s>=cut and tp}

def detached_load(root,name,device):
    p=root/"checkpoints"/(name+".pt")
    if not p.is_file():raise ValueError("missing verified official base weight")
    m=YOLO(str(p)).model.to(device).float().eval()
    if len(m.names)!=80:raise ValueError("expected COCO checkpoint")
    return m

def validate_names(m,categories):
    if [m.names[i] for i in range(80)] != [x["name"] for x in categories]:
        raise ValueError("checkpoint label IDs differ from original category order")

@torch.inference_mode()
def full_hist(model,data,role,device):
    ids=data.roles(role)
    out={}
    for i in ids:
        inf,meta=data.sample(i,device,SIZE)
        z=checked_raw(model,inf)
        out[i]=matching(decode(z,meta),data.targets(i))
    return out

@torch.inference_mode()
def pair_one(a,b,meta,gt,j,qt,base_events):
    q=a[0].T
    f=b[0].T
    xy=boxes(q,meta)
    io=box_iou(xy,xy.new_tensor([g.box for g in gt]))
    qc,qk=q[:,4:].max(1)
    fc,fk=f[:,4:].max(1)
    opts=torch.where((io[:,j]>=.5)&(qk==gt[j].class_id)&(fk==qk)&(qc<qt)&(fc>=qt))[0]
    if not len(opts):return None
    false_anchors=[k for s,tp,_,_,k in base_events if s>=qt and not tp]
    if not false_anchors:return None
    safe=qk.new_tensor(false_anchors)
    safe=safe[io[safe].max(1).values<.1]
    if not len(safe):return None
    for p in opts[torch.argsort(qc[opts],descending=True)][:16]:
        neg=safe[qc[safe]<fc[p]]
        if not len(neg):continue
        z=a.clone()
        z[0,4:,p]=b[0,4:,p]
        if j not in hit_set(matching(decode(z,meta),gt),qt):continue
        n=neg[qc[neg].argmax()]
        return [0,int(p),int(qk[p]),int(n),int(qk[n])]
    return None

@torch.inference_mode()
def screen(model,data,device,root,name,training_conv):
    ids=data.roles("search")
    fp=full_hist(model,data,"search",device)
    fpcurve=table(fp.values())
    fp_cut=at(fpcurve,cut_idx(fpcurve,len(ids)*4))["cut"]
    banks={}
    scales0=None
    scale_log={}
    for draw in (0,1):
        activ=collect_scales(model,(data.sample(i,device,SIZE)[0] for i in data.roles(f"calibration{draw}")))
        g1=tuple(x for x in G1 if x in activ)
        if len(g1)!=len(G1):raise ValueError(f"{name}: G1 module schema differs")
        if draw==0:scales0=activ
        scale_log[str(draw)]=activ
        q=install_simulation(model,activ,training_conv)
        donor=install_simulation(model,activ,training_conv,keep=g1)
        hist={k:{} for k in ("base","g1","score","box")}
        for step,i in enumerate(ids,1):
            x,meta=data.sample(i,device,SIZE)
            gt=tuple(data.targets(i))
            a,b=checked_raw(q,x),checked_raw(donor,x)
            def hybrid(u,v):return torch.cat((u[:,:4],v[:,4:]),1)
            for k,z in zip(hist,(a,b,hybrid(a,b),hybrid(b,a))):
                hist[k][i]=matching(decode(z,meta),gt)
            if step%100==0:print(f"COCO SCREEN {name} draw={draw} {step}/{len(ids)}",flush=True)
        cut={}
        for k,h in hist.items():
            cr=table(h.values())
            cut[k]=at(cr,cut_idx(cr,len(ids)*4))["cut"]
        pack={}
        for i in ids:
            h={k:hit_set(hist[k][i],cut[k]) for k in hist}
            candidates=(hit_set(fp[i],fp_cut)&h["g1"]&h["score"])-h["base"]-h["box"]
            if not candidates:continue
            gt=tuple(data.targets(i))
            x,meta=data.sample(i,device,SIZE)
            a,b=checked_raw(q,x),checked_raw(donor,x)
            for j in sorted(candidates):
                if gt[j].crowd or gt[j].original_box_area>1024:continue
                pair=pair_one(a,b,meta,gt,j,cut["base"],hist["base"][i])
                if pair is not None:pack[gt[j].target_id]={"image":i,"pair":pair}
        banks[draw]=pack
        print(f"COCO PAIRS {name} draw={draw} targets={len(pack)}",flush=True)
        del q,donor,hist
    stable=sorted(banks[0].keys() & banks[1].keys())
    pairs=defaultdict(list)
    for key in stable:
        row=banks[0][key]
        pairs[row["image"]].append(row["pair"])
    store(root/(name+"_calibration.json"),scale_log)
    store(root/(name+"_screen.json"),{"stable_target_count":len(stable),"stable_image_count":len(pairs),
                                      "minimum_required":MIN_SUPPORT,"pass":len(pairs)>=MIN_SUPPORT})
    store(root/(name+"_local_pairs.json"),pairs)
    return scales0,pairs

@torch.inference_mode()
def generic(q,data,d,device):
    out={}
    for i,pairs in d.items():
        z,meta=data.sample(i,device,SIZE)
        qz=checked_raw(q,z)[0].T
        xy=boxes(qz,meta)
        gt=tuple(t for t in data.targets(i) if not t.crowd)
        g=box_iou(xy,xy.new_tensor([t.box for t in gt]))
        score,cls=qz[:,4:].max(1)
        good=(g>=.5)&(cls[:,None]==cls.new_tensor([t.class_id for t in gt]))
        ps,idx=torch.where(good,score[:,None],-1).max(0)
        good_ids=torch.where(ps>=0)[0]
        bad=torch.where(g.max(1).values<.1)[0]
        if not len(good_ids) or not len(bad):raise ValueError("generic pair coverage unavailable")
        good_ids=good_ids[torch.argsort(ps[good_ids])]
        bad=bad[torch.argsort(score[bad],descending=True)]
        rows=[]
        for k in range(len(pairs)):
            p=idx[good_ids[k%len(good_ids)]]
            n=bad[(k//len(good_ids))%len(bad)]
            rows.append([0,int(p),int(cls[p]),int(n),int(cls[n])])
        out[i]=rows
    return out

def train(model,data,device,root,name,scales,pairs,training_conv,loss_fn):
    q=install_simulation(model,scales,training_conv)
    gener=generic(q,data,pairs,device)
    del q
    attr=SimpleNamespace(**model.args) if isinstance(model.args,dict) else model.args
    for k,v in {"box":7.5,"cls":.5,"dfl":1.5}.items():
        if not hasattr(attr,k):setattr(attr,k,v)
    model.args=attr
    runfile=root/(name+"_train_runs.json")
    runs=load(runfile) if runfile.exists() else []
    done={(r["seed"],r["arm"]):r for r in runs}
    ids=data.roles("search")
    for seed in SEEDS:
        rng=random.Random(seed)
        images=sorted(pairs)
        ordinary_ids=sorted(set(ids)-set(images))
        rng.shuffle(images)
        rng.shuffle(ordinary_ids)
        schedule=[x for j in range(128) for x in (images[j%len(images)],ordinary_ids[j%len(ordinary_ids)])]
        for arm in ARMS:
            if (seed,arm) in done:
                if not (root/done[(seed,arm)]["checkpoint"]).is_file():
                    raise ValueError("missing completed checkpoint")
                continue
            torch.manual_seed(seed)
            q=install_simulation(model,scales,training_conv).requires_grad_(True).train()
            for n,m in q.named_modules():
                if isinstance(m,training_conv) and ".dfl." in n:m.original.requires_grad_(False)
            opt=torch.optim.SGD((p for p in q.parameters() if p.requires_grad),lr=1e-5,momentum=.9)
            for j,i in enumerate(schedule):
                batch=data.training_batch(i,device,SIZE)
                pred=q(batch["img"])
                l,_=q.loss(batch,pred)
                if j%2==0 and arm!="ordinary_qat":
                    bank=pairs if arm=="diagnostic_rank_qat" else gener
                    pp=torch.tensor(bank[i],dtype=torch.long,device=device)
                    l=l.sum()+RANK_WEIGHT*loss_fn(pred["scores"],pp)
                l=l.sum()
                if not torch.isfinite(l):raise ValueError("nonfinite train loss")
                opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(),10,error_if_nonfinite=True)
                opt.step()
            q.eval()
            p=root/f"{name}_{seed}_{arm}.pt"
            temp=p.with_suffix(".partial")
            torch.save({k:v.detach().cpu() for k,v in q.state_dict().items()},temp)
            temp.replace(p)
            histories=full_hist(q,data,"threshold",device)
            c=table(histories.values())
            pt=at(c,cut_idx(c,4*len(histories)))
            runs.append({"model":name,"seed":seed,"arm":arm,"checkpoint":p.name,"threshold":pt["cut"],"train_threshold_fp":pt["fp"]})
            store(root/(name+"_train_runs.json"),runs)
            print(f"COCO TRAIN DONE {name} {seed} {arm}",flush=True)
            del q
    return runs

def common_budget(curves,cap):
    data=None
    for curve in curves:
        cut_idx(curve,cap)
        valid=set(map(int,curve[1][curve[1]<=cap]))
        data=valid if data is None else data&valid
    if not data:raise ValueError("no equal FP count")
    return max(data)

def self_check():
    from coco_adapter import Target
    g=(Target(1,0,(0,0,10,10),100,False),Target(2,0,(50,50,90,90),1600,True))
    d=(np.array([[0,0,10,10],[0,0,10,10],[55,55,60,60],[100,100,110,110]]),
       np.array([.9,.8,.7,.8]),np.array([0,0,0,0]),np.array([0,1,2,3]))
    h=matching(d,g)
    assert [(r[1],r[2],r[3]) for r in h]==[(1,1,0),(0,0,-1),(0,0,-1)]
    c=table([h])
    assert at(c,cut_idx(c,1))=={"cut":.9,"fp":0,"hits":1,"small_hits":1}
    assert common_budget([c,c],2)==2
    print("COCO_LOGIC_TEST_PASS")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--legacy-qat-dir",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--model",choices=MODELS,required=False)
    p.add_argument("--self-check",action="store_true")
    a=p.parse_args()
    if a.self_check:return self_check()
    if not a.legacy_qat_dir or not a.model:raise ValueError("specify model and legacy QAT convolution source")
    sys.path.insert(0,str(a.legacy_qat_dir.resolve()))
    from qat_core import TrainingConv,ranking_loss
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=a.root.resolve()
    data=CocoTrain(root/"train_roles.json",root/"train2017")
    m=detached_load(root,a.model,a.device)
    validate_names(m,data.data["category_map"])
    counts=root/(a.model+"_screen.json")
    bank=root/(a.model+"_local_pairs.json")
    calib=root/(a.model+"_calibration.json")
    if counts.exists() and bank.exists() and calib.exists():
        scales=load(calib)["0"]
        pairs={int(k):v for k,v in load(bank).items()}
        if len(pairs)!=load(counts)["stable_image_count"]:
            raise ValueError("incomplete saved COCO screen")
    else:
        scales,pairs=screen(m,data,a.device,root,a.model,TrainingConv)
    if len(pairs)<MIN_SUPPORT:
        print(f"COCO FEASIBILITY STOP {a.model} {len(pairs)}/{MIN_SUPPORT}",flush=True)
        return
    train(m,data,a.device,root,a.model,scales,pairs,TrainingConv,ranking_loss)

if __name__=="__main__":main()