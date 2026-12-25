"""Frozen 1078 monument candidate compared to independently held-out native
perspectives. Hand-read silhouette edges entered after fit, not used to refit."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'memorial-1078';r=json.load(open(d/'geometry-1078-private.json'));P=[np.asarray(q) for q in r['pylonVertices']];F=r['faces'];V={q['name']:q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='holdout'}
marks={'holdout--160':{'topY':230,'rows':[[280,178,205],[350,170,216],[414,161,220]]},'holdout--83':{'topY':251,'rows':[[300,175,205],[360,166,210],[416,159,217]]},'holdout-121':{'topY':310,'rows':[[344,140,155],[375,135,159],[400,130,160]]}}
def proj(P,q):
 a=(np.asarray(P)-q['C'])@np.asarray(q['R']).T;return a[...,:2]/a[...,2,None]*q['F']+[q['shape'][1]/2,q['shape'][0]/2]
def bounds(h,y):
 xs=[a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]) for a,b in zip(h,np.roll(h,-1,0)) if min(a[1],b[1])<=y<max(a[1],b[1])];return (min(xs),max(xs)) if xs else (None,None)
rows=[];proof=Image.new('RGB',(3*500,550),'#232323');draw=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
for i,(k,m) in enumerate(marks.items()):
 q=V[k];im=Image.open(p/(k+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im);h=cv2.convexHull(proj(np.concatenate(P),q).astype('f4')).reshape(-1,2);err=[]
 for v in P:
  xy=proj(v,q)
  for f in F:dr.line([tuple(xy[j]) for j in f]+[tuple(xy[f[0]])],fill='#56ffab',width=2)
 for y,l,r in m['rows']:
  l0,r0=bounds(h,y);dr.line((l,y,r,y),fill='#ffbd55',width=2)
  if l0 is not None:err.extend([abs(l-l0),abs(r-r0)])
 row={'case':k,'medianEdgeErrorPx':float(np.median(err)) if err else None,'topApproxErrorPx':float(abs(h[:,1].min()-m['topY'])),'independentEdgeSamples':len(err)};rows.append(row);im=im.crop((65,160,300,490));im.thumbnail((495,510));proof.paste(im,(i*500,0));draw.text((i*500+3,518),k+' | green frozen fit, gold reserve observations',font=font,fill='white')
proof.save(d/'reserve-proof-1079-private.jpg',quality=94);(d/'reserve-1079-public.json').write_text(json.dumps({'rows':rows,'limits':'Approximate hand-read exterior edges at 900×640; top partially overlaps distant buildings. No whole-scene render or measured hidden geometry claimed.'},indent=2));print(rows)
