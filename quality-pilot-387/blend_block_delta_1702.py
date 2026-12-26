"""Byte-exact, dependency-free delta for *uncompressed* Blender files.
Matches exact block payload hashes against the known packed baseline; does
not reinterpret or change any geometry, image pixels, or pointer headers.
Recovery must verify the exact baseline and target SHA256 before use.
"""
from pathlib import Path
import argparse,hashlib,struct,gzip,json,os
HDR=struct.Struct('<4siQii')
L=struct.Struct('<I')
COPY=struct.Struct('<QI')
def digest(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blocks(p):
 with open(p,'rb')as f:
  h=f.read(12)
  if not h.startswith(b'BLENDER-v'):raise ValueError('Only uncompressed 64-bit little-endian .blend supported')
  yield 0,h,b''
  while True:
   pos=f.tell();h=f.read(HDR.size)
   if not h:break
   if len(h)!=HDR.size:raise ValueError('truncated header')
   tag,n,*_=HDR.unpack(h)
   if n<0 or n>os.path.getsize(p)-f.tell():raise ValueError('bad block length')
   b=f.read(n)
   if len(b)!=n:raise ValueError('truncated payload')
   yield pos+HDR.size,h,b
   if tag==b'ENDB':
    t=f.read()
    if t:yield f.tell()-len(t),t,b''
    break
def make(base,target,delta):
 index={}
 for offset,h,b in blocks(base):
  if len(b)>=1024:index[(len(b),hashlib.sha256(b).digest())]=offset
 meta={'format':'BundBlendDelta1','baseSHA256':digest(base),'targetSHA256':digest(target),'baseBytes':os.path.getsize(base),'targetBytes':os.path.getsize(target)}
 copied=0;literal=0;count=0
 with gzip.GzipFile(filename=delta,mode='wb',compresslevel=5,mtime=0)as out:
  m=json.dumps(meta,separators=(',',':')).encode();out.write(b'BBD1'+L.pack(len(m))+m)
  for off,h,b in blocks(target):
   hit=index.get((len(b),hashlib.sha256(b).digest()))if len(b)>=1024 else None
   if hit is None:
    v=h+b;out.write(b'L'+L.pack(len(v))+v);literal+=len(v)
   else:
    out.write(b'L'+L.pack(len(h))+h);out.write(b'C'+COPY.pack(hit,len(b)));copied+=len(b);count+=1;literal+=len(h)
  out.write(b'E')
 return {**meta,'copiedPayloadBytes':copied,'literalBytes':literal,'copiedBlocks':count,'deltaBytes':os.path.getsize(delta),'deltaSHA256':digest(delta)}
def apply(base,delta,target):
 p=Path(target)
 with gzip.open(delta,'rb')as d,open(base,'rb')as b:
  if d.read(4)!=b'BBD1':raise ValueError('bad delta magic')
  m=json.loads(d.read(L.unpack(d.read(L.size))[0]))
  if os.path.getsize(base)!=m['baseBytes'] or digest(base)!=m['baseSHA256']:raise ValueError('base mismatch')
  h=hashlib.sha256();written=0
  with p.open('wb')as o:
   while True:
    code=d.read(1)
    if code==b'E':break
    if code==b'L':
     n=L.unpack(d.read(L.size))[0];data=d.read(n)
    elif code==b'C':
     off,n=COPY.unpack(d.read(COPY.size));b.seek(off);data=b.read(n)
    else:raise ValueError('bad opcode')
    if len(data)!=n:raise ValueError('short read')
    o.write(data);h.update(data);written+=n
  if written!=m['targetBytes']or h.hexdigest()!=m['targetSHA256']:raise ValueError('target mismatch')
 return {'verifiedTargetBytes':written,'verifiedTargetSHA256':h.hexdigest()}
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['make','apply']);ap.add_argument('base');ap.add_argument('second');ap.add_argument('third');a=ap.parse_args()
 print(json.dumps((make if a.mode=='make' else apply)(a.base,a.second,a.third),indent=2))
