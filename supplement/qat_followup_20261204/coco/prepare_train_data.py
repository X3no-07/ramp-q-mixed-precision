"""Download and verify only the published COCO annotations and frozen train images."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import requests

SIZE=252907541
SHA="113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
URL="https://fast-ai-coco.s3.amazonaws.com/annotations_trainval2017.zip"
TAG='"fc4f3b7019b3f5e1dd15a1d692a789fb-31"'
BLOCK=4194304
root=Path(__file__).resolve().parent

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def chunk(i):
    a=i*BLOCK
    b=min(SIZE,(i+1)*BLOCK)-1
    with requests.get(URL,headers={"Range":f"bytes={a}-{b}","If-Match":TAG,"Accept-Encoding":"identity"},
                      timeout=(10,60),stream=True) as r:
        if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b}/{SIZE}" or r.headers.get("ETag")!=TAG:
            raise OSError(f"range download not honored: {r.status_code}")
        data=r.content
    if len(data)!=b-a+1:
        raise OSError("wrong range length")
    return data

def step(source,*args):
    subprocess.run([sys.executable,"-B",str(root/source),*map(str,args)],check=True,cwd=root)

def main():
    source=root/"annotations_trainval2017.zip"
    if not source.exists():
        out=root/"annotations_s3_range.partial"
        with out.open("wb") as f, ThreadPoolExecutor(max_workers=8) as pool:
            for k,data in enumerate(pool.map(chunk,range((SIZE+BLOCK-1)//BLOCK)),1):
                f.write(data)
                if k%8==0:print(f"ANNOTATION_CHUNKS {k}/{(SIZE+BLOCK-1)//BLOCK}",flush=True)
        if digest(out)!=SHA:raise ValueError("annotation SHA differs from TFDS published checksum")
        out.replace(source)
    if digest(source)!=SHA:raise ValueError("existing annotation file did not match official SHA")
    print(f"ANNOTATIONS_VERIFIED {SHA}",flush=True)
    manifest=root/"train_roles.json"
    if not manifest.exists():
        step("coco_protocol.py","train-manifest",source,manifest)
    print(f"TRAIN_MANIFEST_READY {digest(manifest)}",flush=True)
    step("fetch_train_subset.py",manifest,root/"train2017","--workers",10)
    print("COCO_TRAIN_DATA_READY",flush=True)
if __name__=="__main__":main()