"""Actual west facade comparison against identical scoped-cleaned base.
Source projection fixes the facade-region mask. Evaluate combined tree
candidate separately once its actual frames exist."""
import json,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))};P=[json.load(open(R/'original-corridor-west-facade-tiles-private.json')),json.load(open(R/'original-corridor-west-facade-left-tiles-private.json'))];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);mode=sys.argv[1] if len(sys.argv)>1 else 'facade';assert mode in ('facade','combined');out=[];sheet=Image.new('RGB',(1350,750),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((9,21,27)):
 q=cs[i];assert q['part']=='holdout';src=np.asarray(Image.open(R/f'original-corridor-west-{i}-holdout-source-private.jpg').convert('RGB')).astype(float)/255;prior=(R/f'original-corridor-west-prior-{i}-actual-private.png' if i==9 else R/f'original-corridor-cleanup-west-{i}-actual-private.png') if mode=='facade' else R/f'original-corridor-west-facade-{i}-actual-private.png';a=np.asarray(Image.open(prior).convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'original-corridor-west-{mode}-{i}-actual-private.png').convert('RGB')).astype(float)/255
 mask=Image.new('L',(900,450));d=ImageDraw.Draw(mask)
 for r in P:
  o=np.asarray(r['center']);t=np.asarray(r['tangent']);lo,hi=r['along'];z0,z1=r['height'];w=np.array([np.r_[o+x*t,z]for x in (lo,hi)for z in (z0,z1)])@B;v=(w-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(v[:,2,None],.001)
  if min(v[:,2])>.25:
   hull=ConvexHull(xy);d.polygon([tuple(t)for t in xy[hull.vertices]],fill=255)
 m=np.asarray(mask)>0;o=dict(row=i,facadeRegionPixels=int(m.sum()))
 for key,t in [('fixedFacadeRegion',m),('fullFrame',np.ones_like(m))]:
  e0=float(np.mean(abs(a[t]-src[t]))) if t.any() else None;e1=float(np.mean(abs(b[t]-src[t]))) if t.any() else None;o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0 if e0 else None)
 print(o,flush=True);out.append(o)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior cleaned' if mode=='facade' else 'facade-only prior',a),(mode+' physical candidate',b)]):
  pic=Image.fromarray(np.uint8(np.clip(img*255,0,255)));sheet.paste(pic.resize((450,225)),(k*450,j*250+20));draw.text((k*450+4,j*250+4),str(i)+' '+lab,fill='white')
sheet.save(R/f'original-corridor-west-{mode}-comparison-private.jpg',quality=93);(R/f'original-corridor-west-{mode}-metrics-private.json').write_text(json.dumps(out,indent=2))
