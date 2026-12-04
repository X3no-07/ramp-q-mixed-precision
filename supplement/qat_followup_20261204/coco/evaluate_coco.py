"""Evaluate frozen COCO W8A8 QAT arms; validation is gated by an unchanged seal."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import torch
from coco_adapter import CocoTrain,checked_raw
from coco_protocol import hashfile,release
from replicate import ARMS,BUDGETS,DETCAP,FLOOR,NMS,SEEDS,SIZE,at,by_fp,common_budget,decode,detached_load,load,matching,store,table

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--root",type=Path,required=True)
    q.add_argument("--seal",type=Path,required=True)
    q.add_argument("--val-images",type=Path,required=True)
    q.add_argument("--legacy-qat-dir",type=Path,required=True)
    q.add_argument("--device",default="cuda:0")
    a=q.parse_args()
    root=a.root.resolve()
    source=root/"annotations_trainval2017.zip"
    val=root/"released_val_ids.json"
    if not val.exists():release(source,a.seal,root,val)
    else:
        tmp=root/"recheck_release.json"
        release(source,a.seal,root,tmp)
        try:
            if tmp.read_bytes()!=val.read_bytes():raise ValueError("released validation IDs differ")
        finally:
            tmp.unlink()
    seal=load(a.seal)
    if hashfile(Path(__file__))!=seal["evaluation_code"]["sha256"]:
        raise ValueError("currently executing evaluator differs from frozen code")
    checks={r["file"]:r["sha256"] for r in seal.get("supporting_code",[])}
    for name in ("coco_adapter.py","coco_protocol.py","replicate.py","qat_core.py"):
        path= a.legacy_qat_dir/name if name=="qat_core.py" else Path(__file__).resolve().parent/name
        if hashfile(path)!=checks.get(name):raise ValueError(f"active source not frozen: {name}")
    sys.path.insert(0,str(root/"dependencies"))
    sys.path.insert(0,str(a.legacy_qat_dir))
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from qat_core import TrainingConv
    from coco_adapter import install_simulation
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    ids=load(val)["image_ids"]
    with ZipFile(source) as z,z.open("annotations/instances_val2017.json") as fh: raw=json.load(fh)
    cats=sorted(raw["categories"],key=lambda r:r["id"])
    cat_ids=[k["id"] for k in cats]
    data=CocoTrain.__new__(CocoTrain)
    data.root=a.val_images.resolve()
    data.map={c:i for i,c in enumerate(cat_ids)}
    img={str(i["id"]):dict(i,annotation=[]) for i in raw["images"]}
    for x in raw["annotations"]:img[str(x["image_id"])]["annotation"].append(x)
    data.data={"images":img}
    gt=COCO()
    gt.dataset=raw
    gt.createIndex()
    clibs=load(root/seal["calibration_metadata"]["file"])
    curves={}
    stats={}
    capcount={}
    for rr in seal["runs"]:
        m=rr["model"]
        seed=rr["seed"]
        arm=rr["arm"]
        name=f"{m}/{seed}/{arm}"
        model=detached_load(root,m,a.device)
        if hashfile(root/"checkpoints"/(m+".pt"))!=clibs[m]["base_checkpoint_sha256"]:
            raise ValueError("official checkpoint changed after freeze")
        model=install_simulation(model,clibs[m]["draw0"],TrainingConv).eval()
        checkpoint=root/rr["checkpoint"]["file"]
        model.load_state_dict(torch.load(checkpoint,map_location=a.device,weights_only=True),strict=True)
        dets=[]
        events=[]
        saturated=0
        with torch.inference_mode():
            for step,i in enumerate(ids,1):
                x,meta=data.sample(i,a.device,SIZE)
                d=decode(checked_raw(model,x),meta)
                xy,conf,cls,_=d
                saturated+=len(conf)==DETCAP
                events.append(matching(d,data.targets(i)))
                for bb,s,k in zip(xy,conf,cls):
                    x1,y1,x2,y2=map(float,bb)
                    dets.append(dict(image_id=i,category_id=cat_ids[k],bbox=[x1,y1,x2-x1,y2-y1],score=float(s)))
                if step%250==0:print(f"COCO VAL {name} {step}/{len(ids)}",flush=True)
        if not dets:raise ValueError("empty detections")
        evaluator=COCOeval(gt,gt.loadRes(dets),"bbox")
        evaluator.params.imgIds=ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        labels=("AP","AP50","AP75","APs","APm","APl","AR1","AR10","AR100","ARs","ARm","ARl")
        curve=table(events)
        curves[name]=curve
        idx=np.flatnonzero(curve[0]>=rr["threshold"])
        # Scores in table are descending; report threshold transferred from disjoint train2017.
        transfer=at(curve,int(idx[-1])) if len(idx) else at(curve,0)
        stats[name]={"coco":dict(zip(labels,map(float,evaluator.stats))),"validation_fp_at_transferred_threshold":transfer,
                     "transferred_threshold":rr["threshold"],"images_at_detection_cap":saturated}
        store(root/"coco_validation_partial.json",stats)
        del model,evaluator,dets
    matched={}
    nsmall=sum(not t.crowd and t.original_box_area<=1024 for i in ids for t in data.targets(i))
    nall=sum(not t.crowd for i in ids for t in data.targets(i))
    for m in sorted(set(r["model"] for r in seal["runs"])):
        c={k:v for k,v in curves.items() if k.startswith(m+"/")}
        matched[m]={}
        for b in BUDGETS:
            cap=b*len(ids)
            try:
                exact=common_budget(list(c.values()),cap)
            except ValueError:
                matched[m][str(b)]={"status":"unavailable","reason":"low confidence floor/detection cap insufficient"}
                continue
            rows={}
            for k,v in c.items():
                pt=by_fp(v,exact)
                pt["small_recall"]=pt["small_hits"]/nsmall
                pt["all_recall"]=pt["hits"]/nall
                rows[k]=pt
            matched[m][str(b)]={"matched_fp":exact,"runs":rows}
    store(root/"coco_validation_results.json",{"scope":"Official COCO2017 val split external to new QAT tuning; pretrained detector has prior COCO exposure",
          "validation_images":len(ids),"noncrowd_annotations":nall,"small_box_annotations":nsmall,"score_floor":FLOOR,"nms_iou":NMS,
          "detection_cap_per_image":DETCAP,"exact_fp_matching":matched,"standard_coco_and_threshold_transfer":stats})
    print("COCO VAL DONE",flush=True)
if __name__=="__main__":main()