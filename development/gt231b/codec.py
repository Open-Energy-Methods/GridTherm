"""Lossless compact storage of homogeneous JSON-row columns.

Floating-point values are preserved as little-endian IEEE binary64 bits,
including signed zero; exact canonical row digests verify decoding.
"""
import json,lzma,struct,hashlib
import numpy as np

def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def encode(groups):
    meta=[];chunks=[];seen={}
    for group in groups:
        rows=group["rows"];n=len(rows)
        if not n:raise ValueError("empty record")
        keys=list(rows[0]);assert all(list(r)==keys for r in rows)
        cols=[]
        for key in keys:
            v=[r[key] for r in rows]; t=type(v[0])
            assert all(type(x)==t for x in v)
            if t==float:
                a=np.asarray(v,dtype="<f8")
                assert np.isfinite(a).all()
                raw=a.view(np.uint8).reshape(n,8).T.copy().tobytes();typ="f8"
            elif t==int:
                a=np.asarray(v,dtype="<i8")
                raw=a.view(np.uint8).reshape(n,8).T.copy().tobytes();typ="i8"
            elif t==bool:
                raw=np.packbits(np.array(v,dtype=np.uint8),bitorder="little").tobytes();typ="bool"
            elif t==str:
                raw=json.dumps(v,ensure_ascii=True,separators=(",",":")).encode();typ="str"
            else:raise ValueError("unsupported record type")
            lookup=(typ,n,raw)
            if lookup not in seen:
                seen[lookup]=len(chunks);chunks.append(raw)
            cols.append([key,typ,seen[lookup]])
        meta.append(dict(fingerprint=group["fingerprint"],n=n,cols=cols,digest=digest(rows)))
    header=json.dumps(dict(groups=meta,lengths=[len(c) for c in chunks]),separators=(",",":")).encode()
    return lzma.compress(struct.pack("<Q",len(header))+header+b"".join(chunks),preset=9)

def decode(payload):
    raw=lzma.decompress(payload)
    h,=struct.unpack("<Q",raw[:8]);meta=json.loads(raw[8:8+h]);offset=8+h
    chunks=[]
    for size in meta["lengths"]:
        chunks.append(raw[offset:offset+size]);offset+=size
    if offset!=len(raw):raise ValueError("payload length mismatch")
    out=[]
    for g in meta["groups"]:
        n=g["n"];columns={}
        for key,typ,index in g["cols"]:
            b=chunks[index]
            if typ in ("f8","i8"):
                v=np.frombuffer(b,dtype=np.uint8).reshape(8,n).T.copy().view("<"+typ).reshape(n).tolist()
            elif typ=="bool":v=np.unpackbits(np.frombuffer(b,dtype=np.uint8),bitorder="little")[:n].astype(bool).tolist()
            elif typ=="str":v=json.loads(b)
            else:raise ValueError("unknown column type")
            if len(v)!=n:raise ValueError("column length mismatch")
            columns[key]=v
        rows=[dict(zip(columns,vals)) for vals in zip(*columns.values())]
        if digest(rows)!=g["digest"]:raise ValueError("decoded record digest mismatch")
        out.append(dict(fingerprint=g["fingerprint"],rows=rows))
    return out
