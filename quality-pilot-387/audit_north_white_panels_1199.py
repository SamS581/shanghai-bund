"""Diagnose apparent sky-colored rectangles in actual current rendered
northern skyline. Re-raster frozen modeled geometry and identify the
dominant visible building IDs; use existing training images to quantify
sky/colored facade evidence. Existing render reserves are diagnostic,
not used to fit replacement material."""
from pathlib import Path
import json,struct,subprocess,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/white-panels-1199';d.mkdir(exist_ok=True);base=p/'north-context-1016'
D=json.load(open(base/'actual-north-context-1029-private.json'));G=json.load(open(base/'joint-bank-1091/geometry-1091-private.json'));over={q['object']:q for q in G.values()};Q=json.load(open(base/'views-1016-private.json'));T=[]
for i,q in enumerate(D):
 q=over.get(q['object'],q);V=np.asarray(q['V'],dtype='f4')
 for face in q['F']:
  for k in range(1,len(face)-1):T.append((V[[face[0],face[k],face[k+1]]],i))
with (d/'raster.in').open('wb') as f:
 f.write(struct.pack('<ii',len(T),len(Q)))
 for v,i in T:f.write(v.astype('<f4').tobytes());f.write(struct.pack('<i',i))
 for q in Q:
  H,W=q['shape'];f.write(np.asarray(q['C'],dtype='<f4').tobytes());f.write(np.asarray(q['R'],dtype='<f4').tobytes());f.write(struct.pack('<iiffff',W,H,q['F'],q['F'],W/2,H/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(d/'raster.in'),str(d/'raster.out')],check=True)
raw=(d/'raster.out').read_bytes();off=0;maps={}
for q in Q:
 H,W=q['shape'];N=H*W
 # output fixed dimensions from camera, IDs then metric depth
 ids=np.frombuffer(raw,dtype='<i4',count=N,offset=off).reshape(H,W).copy();off+=4*N;dep=np.frombuffer(raw,dtype='<f4',count=N,offset=off).reshape(H,W).copy();off+=4*N;maps[q['name']]=(dep,ids)
# Fixed diagnostic patches from observed actual render (exclude background),
# not training masks or material choice.
patches={'holdout--160':{'panel-A':(506,290,598,342),'panel-B':(645,298,708,353),'vertical-seam':(371,230,397,375),'panel-C':(248,292,273,319)}}
report=[];targets=set()
for key,regions in patches.items():
 src=Image.open(base/(key+'-private.png')).convert('RGB');actual=Image.open(p/'north-native-low-lights-1185-actual'/(key+'-lowlight-oidn.png')).convert('RGB');A=np.asarray(actual,'f4')/255;S=np.asarray(src,'f4')/255;dep,ids=maps[key];proof=Image.new('RGB',(actual.width*2,actual.height+22),'#222');dr=ImageDraw.Draw(proof);proof.paste(src,(0,22));proof.paste(actual,(actual.width,22));dr.text((4,3),'Independent native source',fill='white');dr.text((actual.width+4,3),'Actual renderer / modeled ID diagnostic',fill='white')
 for name,(x0,y0,x1,y1) in regions.items():
  M=np.zeros(ids.shape,bool);M[y0:y1,x0:x1]=True;u,c=np.unique(ids[M],return_counts=True);sort=np.argsort(-c);top=[]
  for i,n in zip(u[sort][:4],c[sort][:4]):
   o=D[i]['object'] if i>=0 else 'no modeled city triangle';top.append({'id':int(i),'object':o,'fraction':float(n/M.sum())});
   if i>=0 and n/M.sum()>.10:targets.add(int(i))
  report.append({'view':key,'patch':name,'rect':[x0,y0,x1,y1],'topModelIDs':top,'actualMedianRGB':np.median(A[M],0).tolist(),'sourceMedianRGB':np.median(S[M],0).tolist()})
  for xoff in (0,actual.width):dr.rectangle((x0+xoff,y0+22,x1+xoff,y1+22),outline='red',width=2);dr.text((x0+xoff,y0+5),name,fill='white',stroke_width=1,stroke_fill='black')
 proof.save(d/'white-panels-diagnostic-1199-private.jpg',quality=94)
# Training diagnostics: measured surface RGB in each implicated object,
# compare per-camera visible non-sky-like vs sky-like color using simple
# source sky-neighbor appearance, not holdout.
train=[]
for i in sorted(targets):
 rows=[]
 for q in Q:
  if q['role']!='train':continue
  dep,ids=maps[q['name']];mask=ids==i;src=np.asarray(Image.open(base/(q['name']+'-private.png')).convert('RGB'),dtype='f4')/255
  if mask.sum()<100:continue
  sky=src[10:55,20:src.shape[1]-20].reshape(-1,3);med=np.median(sky,0);a=src[mask];delta=np.linalg.norm(a-med,axis=-1);skyLike=delta<.10
  rows.append({'source':q['name'],'pixels':int(mask.sum()),'skyLikeFraction':float(skyLike.mean()),'sourceNonSkyMedian':np.median(a[~skyLike],0).tolist() if (~skyLike).sum()>20 else None})
 train.append({'id':i,'object':D[i]['object'],'rows':rows})
(d/'audit-1199-private.json').write_text(json.dumps({'patches':report,'training':train},indent=2));pub={'patches':report,'training':train,'limits':'Approximate raster of same authored mesh envelope and fixed geometry, not renderer ray IDs for all scene blockers. Diagnostic reserve masks identify gross issue only. Future candidate fit must use training sources and a distinct actual test.'};(d/'audit-1199-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2))
