"""Fetch COCO val2017 only after checking completed-arm artifact seal and disjoint IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from zipfile import ZipFile
from coco_protocol import release,hashfile

URL="https://fast-ai-coco.s3.amazonaws.com/val2017.zip"
TAG='"d366be60d3dc737327160d62453e3973-98"'
SIZE=815585330
SHA="4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
BLOCK=8*1024*1024

def get(i):
    a=i*BLOCK
    b=min(SIZE,(i+1)*BLOCK)-1
    with requests.get(URL,headers={"Range":f"bytes={a}-{b}","If-Match":TAG,"Accept-Encoding":"identity"},
                      timeout=(15,90),stream=True) as r:
        if r.status_code!=206 or r.headers.get("ETag")!=TAG or r.headers.get("Content-Range")!=f"bytes {a}-{b}/{SIZE}":
            raise ValueError("validation archive range contract failed")
        data=r.content
    if len(data)!=b-a+1:raise ValueError("validation archive range length mismatch")
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("root","seal"):p.add_argument("--"+a,type=Path,required=True)
    a=p.parse_args()
    root=a.root.resolve()
    gate=root/"released_val_ids.json"
    annot=root/"annotations_trainval2017.zip"
    if gate.exists():
        check=root/"release_check.json"
        release(annot,a.seal,root,check)
        try:
            if check.read_bytes()!=gate.read_bytes():raise ValueError("previously released validation images disagree")
        finally:check.unlink()
    else:
        release(annot,a.seal,root,gate)
    archive=root/"val2017.zip"
    if not archive.exists():
        temporary=root/"val2017.partial"
        if temporary.exists():
            n=temporary.stat().st_size
            if n%BLOCK and n!=SIZE:raise ValueError("invalid interrupted file length")
        else:n=0
        chunks=(SIZE+BLOCK-1)//BLOCK
        with temporary.open("ab") as f, ThreadPoolExecutor(max_workers=6) as pool:
            for j in range(n//BLOCK if n!=SIZE else chunks,chunks,12):
                for v in pool.map(get,range(j,min(j+12,chunks))):f.write(v)
                print(f"COCO VAL ARCHIVE {min(j+12,chunks)}/{chunks}",flush=True)
        if hashfile(temporary)!=SHA:raise ValueError("official validation image SHA mismatch")
        temporary.replace(archive)
    if hashfile(archive)!=SHA:raise ValueError("invalid validation archive")
    import json
    ids=json.loads(gate.read_text(encoding="utf-8"))["image_ids"]
    if len(ids)!=5000 or len(set(ids))!=len(ids):raise ValueError("wrong COCO validation IDs")
    out=root/"val2017"
    out.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        for i in ids:
            name=f"{i:012d}.jpg"
            data=z.read("val2017/"+name)
            path=out/name
            if path.exists():
                if path.read_bytes()!=data:raise ValueError("local image differs from official archive")
                continue
            temp=path.with_suffix(".partial")
            temp.write_bytes(data)
            temp.replace(path)
    print("COCO_VAL_IMAGES_READY 5000",flush=True)
if __name__=="__main__":main()