"""COCO train-only input adapter and simulated W8A8 helpers."""
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

@dataclass(frozen=True)
class Target:
    target_id: int
    class_id: int
    box: tuple
    original_box_area: float
    crowd: bool

class CocoTrain:
    def __init__(self, manifest, image_root):
        d = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if d["protocol"] != "rampq-coco2017-replication-v1":
            raise ValueError("incorrect training manifest protocol")
        self.data, self.root = d, Path(image_root)
        self.map = {item["id"]: k for k, item in enumerate(d["category_map"])}
        assert sorted(self.map) == list(self.map) and len(self.map) == 80
        assert len({i for r in d["roles"].values() for i in r}) == sum(map(len, d["roles"].values()))
        assert {str(i) for r in d["roles"].values() for i in r} == set(d["images"])

    def roles(self, role):
        return tuple(self.data["roles"][role])

    def targets(self, image_id):
        item = self.data["images"][str(image_id)]
        for a in item["annotation"]:
            x, y, w, h = map(float, a["bbox"])
            x1, y1 = np.clip([x, y], 0, [item["width"], item["height"]])
            x2, y2 = np.clip([x+w, y+h], 0, [item["width"], item["height"]])
            if x2 <= x1 or y2 <= y1:
                continue
            yield Target(a["id"], self.map[a["category_id"]],
                         (x1,y1,x2,y2), w*h, bool(a["iscrowd"]))

    def sample(self, image_id, device="cpu", size=640):
        item = self.data["images"][str(image_id)]
        path = self.root/item["file_name"]
        if path.parent.resolve() != self.root.resolve():
            raise ValueError("invalid train image path")
        im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise ValueError("cannot decode train image")
        h,w = im.shape[:2]
        if (h,w) != (item["height"],item["width"]):
            raise ValueError("source image dimensions disagree with COCO metadata")
        s = min(size/w,size/h)
        ww, hh = round(w*s), round(h*s)
        l, t = (size-ww)//2, (size-hh)//2
        canvas = np.full((size,size,3),114,np.uint8)
        canvas[t:t+hh,l:l+ww] = cv2.resize(im,(ww,hh),interpolation=cv2.INTER_LINEAR)
        x = torch.as_tensor(np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)),device=device).float()[None]/255.
        return x, (s,l,t,w,h)

    def training_batch(self, image_id, device="cpu", size=640):
        x,(s,l,t,_,_) = self.sample(image_id,device,size)
        targets = [g for g in self.targets(image_id) if not g.crowd]
        v = torch.as_tensor([g.box for g in targets],device=x.device,dtype=x.dtype).reshape(-1,4)
        v = v*s+v.new_tensor([l,t,l,t])
        b = torch.cat(((v[:,:2]+v[:,2:])/2,v[:,2:]-v[:,:2]),1)/size
        c = x.new_tensor([g.class_id for g in targets]).view(-1,1)
        return {"img":x,"batch_idx":torch.zeros(len(targets),device=x.device,dtype=torch.long),
                "cls":c,"bboxes":b}

def checked_raw(model,x):
    z=model(x)
    if isinstance(z,(list,tuple)):
        z=z[0]
    expected=sum((x.shape[-2]//s)*(x.shape[-1]//s) for s in (8,16,32))
    if z.shape!=(x.shape[0],84,expected) or not torch.isfinite(z).all():
        raise ValueError(f"unexpected 80-class decoded shape {z.shape}")
    return z

def replace(module,name,new):
    parent,_,leaf = name.rpartition(".")
    setattr(module.get_submodule(parent) if parent else module,leaf,new)

@torch.inference_mode()
def collect_scales(model, inputs, per_tensor=1024):
    """Deterministic sampled MSE for float-path convolution inputs; return scalar float scales."""
    vals = {k: [] for k,m in model.named_modules() if isinstance(m,nn.Conv2d)}
    handles=[]
    for name in vals:
        def hook(_, args, n=name):
            x = args[0].detach().reshape(-1)
            if not x.numel(): raise ValueError(f"empty activation at {n}")
            take=torch.linspace(0,x.numel()-1,min(per_tensor,x.numel()),device=x.device).long()
            vals[n].append(x[take].float().cpu())
        handles.append(model.get_submodule(name).register_forward_pre_hook(hook))
    try:
        for x in inputs:
            checked_raw(model,x)
    finally:
        for h in handles: h.remove()
    out={}
    for name,blocks in vals.items():
        if not blocks: raise ValueError(f"missing activation at {name}")
        x=torch.cat(blocks)
        if not torch.isfinite(x).all(): raise ValueError(f"nonfinite activation at {name}")
        hi=x.abs().max().clamp_min(1e-9)
        scales=hi*torch.linspace(.3,1,36)/127
        z=x[None,:]/scales[:,None]
        error=((z.round().clamp(-127,127)*scales[:,None]-x[None,:])**2).mean(1)
        out[name]=float(scales[error.argmin()])
    return out

def install_simulation(model, scales, training_conv, keep=()):
    """All model convolutions simulated except explicitly named diagnostic interventions."""
    q=copy.deepcopy(model)
    rows=[(k,m) for k,m in q.named_modules() if isinstance(m,nn.Conv2d)]
    assert set(scales)=={k for k,_ in rows} and set(keep)<={k for k,_ in rows}
    for name,m in rows:
        s=float(scales[name])
        if not math.isfinite(s) or s<=0: raise ValueError(f"invalid scale at {name}")
        if name not in keep:
            replace(q,name,training_conv(m,m.weight.new_tensor(s)))
    return q