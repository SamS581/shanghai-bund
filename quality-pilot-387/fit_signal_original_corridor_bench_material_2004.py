"""Measure training-photo visible wood edge, polished top and stone colors.
Photographic colors are appearance, not intrinsic light-independent albedo."""
import json,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-next-west-reference-cameras-private.json'))};A=json.load(open(R/'original-corridor-next-bench-material-rois-private.json'))
group={k:[] for k in ('woodEdge','woodTop','stone')}
for i,t in A.items():
 q=C[int(i)];assert q['part']=='train';im=np.asarray(Image.open(R/f'original-corridor-next-west-{i}-train-source-private.jpg').convert('RGB'),float)/255
 for k,rs in t.items():
  for x,y,X,Y in rs:
   px=im[y:Y,x:X].reshape(-1,3)
   if k.startswith('wood'):mask=(px[:,0]>px[:,1]*1.05)&(px[:,0]>px[:,2]*1.08)&(px.mean(1)>.035)
   else:mask=(px.max(1)-px.min(1)<.16)&(px.mean(1)>.07)
   if mask.sum()>10:group[k].append(px[mask])
out={}
for k,v in group.items():
 p=np.concatenate(v);md=np.median(p,0);lin=np.where(md<=.04045,md/12.92,((md+.055)/1.055)**2.4);out[k]=dict(samples=len(p),medianSRGB=md.tolist(),medianLinearAppearance=lin.tolist(),p10p90=np.percentile(p,[10,90],axis=0).tolist())
print(json.dumps(out,indent=2));(R/'original-corridor-next-bench-material-fit-private.json').write_text(json.dumps(out,indent=2))
