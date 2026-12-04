"""Stage a completed, predeclared COCO run for immutable validation."""
import argparse
import json
from pathlib import Path
import shutil
from coco_protocol import freeze, hashfile

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,required=True)
    a.add_argument("--qat-core",type=Path,required=True)
    a.add_argument("--both-models",action="store_true")
    a=a.parse_args()
    root=a.root.resolve()
    selected=("yolov8n","yolo11n") if a.both_models else ("yolov8n",)
    support=("coco_adapter.py","coco_protocol.py","replicate.py","qat_core.py")
    p=root/"qat_core.py"
    if p.exists() and hashfile(p)!=hashfile(a.qat_core):
        raise ValueError("existing staged core disagrees with source")
    if not p.exists():shutil.copyfile(a.qat_core,p)
    meta={};runs=[]
    for m in selected:
        read=lambda p:json.loads(p.read_text(encoding="utf-8"))
        meta[m]={"draw0":read(root/(m+"_calibration.json"))["0"],
                 "base_checkpoint_sha256":hashfile(root/"checkpoints"/(m+".pt"))}
        runs.extend(read(root/(m+"_train_runs.json")))
    for name,data in [
        ("frozen_calibration.json",meta),
        ("freeze_spec.json",{"models":selected,"runs":runs,"development_manifest":"train_roles.json",
                             "evaluation_code":"evaluate_coco.py","calibration_metadata":"frozen_calibration.json",
                             "supporting_code":support}),
    ]:
        p=root/name
        text=json.dumps(data,sort_keys=True,indent=2)+"\n"
        if p.exists() and p.read_text(encoding="utf-8")!=text:
            raise ValueError(f"refusing to replace {name}")
        if not p.exists():p.write_text(text,encoding="utf-8")
    freeze(root/"freeze_spec.json",root/"frozen_run.json")
    print(f"COCO_FREEZE_SHA256 {hashfile(root/'frozen_run.json')}")
if __name__=="__main__":main()