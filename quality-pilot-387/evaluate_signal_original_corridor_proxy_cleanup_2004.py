"""Actual before/after same-source camera cleanup comparison; fixed
projected audited proxy bounds and local exposed-head region."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');west={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))};east={q['row']:q for q in json.load(open(R/'original-corridor-expanded-reference-cameras-private.json'))};P=json.load(open(R/'original-corridor-proxy-component-audit-private.json'))['candidates'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);sheet=Image.new('RGB',(1350,750),'#222');draw=ImageDraw.Draw(sheet);out=[]
for j,(mode,i) in enumerate((('west',21),('west',27),('east',9))):
 q=(west if mode=='west' else east)[i];source=R/(f'original-corridor-west-{i}-holdout-source-private.jpg'if mode=='west'else f'original-corridor-{i}-holdout-source-private.jpg');prior=R/(f'original-corridor-landward-{i}-candidate-actual-private.png'if mode=='west'else f'original-corridor-refined-{i}-refined-actual-private.png')
 src=np.asarray(Image.open(source).convert('RGB')).astype(float)/255;a=np.asarray(Image.open(prior).convert('RGB')).astype(float)/255;b=np.asarray(Image.open(R/f'original-corridor-cleanup-{mode}-{i}-actual-private.png').convert('RGB')).astype(float)/255
 mask=Image.new('L',(900,450));d=ImageDraw.Draw(mask)
 for r in P:
  if not r['matchedActualRay'] or max(r['extent'][:2])>10 or not .1<r['crossFraction']<1.10 or r['lateralResidualM']>4 or r['topAboveDeckM']<1:continue
  p=np.asarray(r['center']);ext=np.asarray(r['extent']);w=np.array([p+ext*np.array([x,y,z])/2 for x in (-1,1)for y in (-1,1)for z in (-1,1)])@B;v=(w-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T;xy=np.asarray(q['principal'])+q['focalPx']*v[:,:2]/np.maximum(v[:,2,None],.001)
  if min(v[:,2])>.25:
   hull=ConvexHull(xy);d.polygon([tuple(t)for t in xy[hull.vertices]],fill=255)
 if mode=='east':d.rectangle((359,306,400,351),fill=255)
 m=np.asarray(mask)>0;o=dict(mode=mode,row=i,affectedRegionPixels=int(m.sum()))
 for key,t in [('affectedRegion',m),('fullFrame',np.ones_like(m))]:
  e0=float(np.mean(abs(a[t]-src[t]))) if t.any() else None;e1=float(np.mean(abs(b[t]-src[t]))) if t.any() else None;o[key]=dict(priorError=e0,afterError=e1,reduction=1-e1/e0 if e0 else None)
 print(o,flush=True);out.append(o)
 for k,(lab,img) in enumerate([('source / independent reserve',src),('prior regional candidate',a),('scope-cleaned candidate',b)]):
  pic=Image.fromarray(np.uint8(np.clip(img*255,0,255)));sheet.paste(pic.resize((450,225)),(k*450,j*250+20));draw.text((k*450+4,j*250+4),str(i)+' '+lab,fill='white')
sheet.save(R/'original-corridor-cleanup-comparison-private.jpg',quality=93);(R/'original-corridor-cleanup-metrics-private.json').write_text(json.dumps(out,indent=2))
