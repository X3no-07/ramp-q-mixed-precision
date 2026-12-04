"""Fetch only frozen train2017 members over HTTPS range requests, verify per-member ZIP CRC."""
import argparse
import concurrent.futures as cf
import io
import json
import struct
import threading
import time
import zipfile
import zlib
from pathlib import Path

import requests

URL = "https://fast-ai-coco.s3.amazonaws.com/train2017.zip"
SIZE = 19336861798
ETAG = '"62ff7d7fbcc7e0c0604cbb0f9047ce77-2306"'
local=threading.local()

def byte_range(first,last):
    if first<0 or not first<=last<SIZE or last-first>32*1024*1024:
        raise ValueError("invalid byte range")
    if not hasattr(local,"session"):
        local.session=requests.Session()
    for retry in range(4):
        try:
            with local.session.get(URL,headers={"Range":f"bytes={first}-{last}","If-Match":ETAG,
                "Accept-Encoding":"identity"},timeout=(8,45),stream=True) as response:
                response.raise_for_status()
                expected=f"bytes {first}-{last}/{SIZE}"
                if response.status_code!=206 or response.headers.get("Content-Range")!=expected or response.headers.get("ETag")!=ETAG:
                    raise RuntimeError("archive ETag or HTTP range changed; refusing to continue")
                b=response.content
                if len(b)!=last-first+1:
                    raise ValueError("short archive range")
                return b
        except requests.RequestException:
            if retry==3: raise
            time.sleep(0.5*2**retry)

class Reader(io.RawIOBase):
    def __init__(self):
        self.at=0
    def tell(self):
        return self.at
    def seek(self,delta,mode=io.SEEK_SET):
        self.at=delta+{io.SEEK_SET:0,io.SEEK_CUR:self.at,io.SEEK_END:SIZE}[mode]
        if not 0<=self.at<=SIZE: raise ValueError("invalid seek")
        return self.at
    def read(self,n=-1):
        first=self.at
        n=SIZE-first if n<0 else min(n,SIZE-first)
        if not n:return b""
        data=byte_range(first,first+n-1)
        self.at+=n
        return data

def fetch(z,p):
    if p.exists():
        b=p.read_bytes()
        if (len(b)==z.file_size and zlib.crc32(b)==z.CRC):return False
        raise ValueError(f"Existing image checksum mismatch: {p.name}")
    if z.file_size>16*1024*1024 or z.compress_size>16*1024*1024:
        raise ValueError("unexpected member size")
    # Read local header plus a bounded allowance for the name and extra fields.
    start=z.header_offset
    b=byte_range(start,start+29+4096+z.compress_size)
    sig,version,flags,method,_,_,crc,cs,fs,n,e=struct.unpack("<4s5H3I2H",b[:30])
    if sig!=b"PK\x03\x04" or flags&1 or method!=z.compress_type or n+e>4096:
        raise ValueError("unexpected ZIP member header")
    if b[30:30+n].decode("ascii")!=z.filename:
        raise ValueError("unexpected ZIP member title")
    comp=b[30+n+e:30+n+e+z.compress_size]
    if method==zipfile.ZIP_STORED:
        data=comp
    elif method==zipfile.ZIP_DEFLATED:
        out=zlib.decompressobj(-15)
        data=out.decompress(comp,z.file_size+1)
        if not out.eof or out.unused_data: raise ValueError("invalid compressed data")
    else:
        raise ValueError("unsupported ZIP compression")
    if len(data)!=z.file_size or zlib.crc32(data)!=z.CRC or data[:2]!=b"\xff\xd8":
        raise ValueError("ZIP CRC or image signature mismatch")
    tmp=p.with_suffix(".partial")
    with tmp.open("wb") as fh:fh.write(data)
    tmp.replace(p)
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--limit",type=int,default=0,help="prefix smoke test only")
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    if not 1<=a.workers<=16:raise ValueError("request concurrency out of range")
    d=json.loads(a.manifest.read_text(encoding="utf-8"))
    if d["protocol"]!="rampq-coco2017-replication-v1":
        raise ValueError("not a frozen train manifest")
    ids=[j for role in ("calibration0","calibration1","threshold","search") for j in d["roles"][role]]
    if a.limit:ids=ids[:a.limit]
    assert len(ids)==len(set(ids))
    root=a.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(Reader()) as zz:
        rows=[(zz.getinfo(f"train2017/{i:012d}.jpg"),root/f"{i:012d}.jpg") for i in ids]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(fetch,z,path) for z,path in rows]
        done=new=0
        for f in cf.as_completed(futures):
            new+=int(f.result())
            done+=1
            if done%100==0 or done==len(rows):print(f"TRAIN_COCO_IMAGES {done}/{len(rows)} downloaded={new}",flush=True)
    if done!=len(rows):raise ValueError("incomplete image fetch")

if __name__=="__main__":
    main()