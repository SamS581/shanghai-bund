"""Fit source architectural vertical surface segments to calibrated tracks.
Require corroborated vertical spread, planar residual and contiguous extent.
No source holdout used. Plane shells approximate visible building frontages,
not full building scans."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-north-architecture-points-private.npz');p=D['world'][:,[0,2,1]]*[1,-1,1]
n=len(p);usable=np.arange(n);rng=np.random.default_rng(1201);records=[];removed=[]
for j in range(18):
 if len(usable)<12:break
 a=p[usable,:2];h=p[usable,2];best=None
 for _ in range(1800):
  a0,a1=rng.integers(0,len(a),2);v=a[a1]-a[a0];ln=np.linalg.norm(v)
  if ln<7:continue
  t=v/ln;u=np.array([-t[1],t[0]]);d=abs((a-a[a0])@u);good=d<.8
  if good.sum()<11 or np.ptp(h[good])<6:continue
  count=int(good.sum())
  if best is None or count>best[0]:best=(count,good)
 if best is None:break
 v=usable[best[1]];base=p[v,:2].mean(0);_,_,vv=np.linalg.svd(p[v,:2]-base,full_matrices=False);t=vv[0];u=np.array([-t[1],t[0]]);dd=(p[usable,:2]-base)@u;v=usable[abs(dd)<1.0];ln=(p[v,:2]-base)@t;order=np.argsort(ln);cut=np.flatnonzero(np.diff(ln[order])>16)+1
 for z in np.split(order,cut):
  ids=v[z]
  if len(ids)<10:continue
  lengths=(p[ids,:2]-base)@t;hq=np.percentile(p[ids,2],[2,98]);lo,hi=np.percentile(lengths,[1,99]);res=np.median(abs((p[ids,:2]-base)@u))
  if hi-lo<6 or hq[1]-hq[0]<5 or res>.65:continue
  # Physical front is not a full wall yet. Only use bounded supported length
  # and height; source texture must be projected separately.
  records.append(dict(name=len(records),center=base.tolist(),tangent=t.tolist(),normal=u.tolist(),along=[float(lo),float(hi)],height=hq.tolist(),points=len(ids),medianResidualM=float(res),rgba=None));removed.extend(ids.tolist());print('plane',records[-1],flush=True)
 usable=usable[~np.isin(usable,v)]
(R/'original-corridor-third-north-facade-planes-private.json').write_text(json.dumps(records,indent=2));mn=p[:,:2].min(0);mx=p[:,:2].max(0);pix=lambda a:(np.asarray(a)-mn)/(mx-mn)*np.array([900,500])+20
img=Image.new('RGB',(960,550),'#161823');dr=ImageDraw.Draw(img)
for xy,z in zip(pix(p[:,:2]),p[:,2]):dr.ellipse((xy[0]-1,xy[1]-1,xy[0]+1,xy[1]+1),fill=(int(np.clip(z*4,25,255)),180,240-int(np.clip(z*3,0,220))))
for q in records:
 a=np.array(q['center']);t=np.array(q['tangent']);lo,hi=q['along'];v=pix(np.stack([a+t*lo,a+t*hi]));dr.line([tuple(v[0]),tuple(v[1])],fill='orange',width=3);dr.text(tuple(v.mean(0)),str(q['name']),fill='white')
img.save(R/'original-corridor-third-north-facade-planes-review-private.jpg',quality=95)
print('qualified segments',len(records),'tracks',len(set(removed)),flush=True)
