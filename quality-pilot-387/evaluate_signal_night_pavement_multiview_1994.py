"""Actual equal-camera render appearance diagnostics. Nearby source photos
have different camera positions and unknown exposure; no same-camera metric."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageOps,ImageDraw
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
boxes={63:{'upper':(8,150,150,210)},64:{'upper':(5,170,130,217),'lower':(185,102,238,150)},66:{'upper':(3,174,80,212),'lower':(177,108,227,143)}}
variants=['night-busflower-edge','night-light-trial-edge','night-light-low-trial-edge']
results={}
for i,patches in boxes.items():
 results[str(i)]={}
 for k in variants:
  f=R/f'lower-plaza-walk{i}-{k}-private.png'
  if not f.exists():continue
  im=np.asarray(Image.open(f).convert('RGB').resize((330,218)),float)/255
  results[str(i)][k]={name:np.percentile(im[y:Y,x:X]@np.array([.2126,.7152,.0722]),[10,50,90]).tolist()for name,(x,y,X,Y)in patches.items()}
src=json.loads((R/'night-pavement-reference-public.json').read_text())['patches'];ref=[a['luminanceEncodedPercentiles'][1]for a in src]
out={'limits':'Same rendered camera in each pair, nearby reference photos differ in view/exposure; encoded intensities only. Local trial selection based on visual inspection plus broad source ranges, not calibrated photometry.','nearbyNightSourceMedianRange':[min(ref),max(ref)],'results':results,'selectedInferredLightW':120,'rejectedLowW':60,'reason':'120W substantially reduces flat artificially bright near deck while retaining more of the already-dark lower plaza. 60W is closer to nearby upper-pavement intensity but darkens lower plaza further. Restore localized observed light sources next.'}
(R/'night-pavement-multiview-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# Owner-only actual render proof (no source photo inclusion).
proof=Image.new('RGB',(1300,3*465),(19,22,26));d=ImageDraw.Draw(proof)
for j,i in enumerate(boxes):
 for n,k in enumerate(variants[:2]):
  im=Image.open(R/f'lower-plaza-walk{i}-{k}-private.png').convert('RGB');proof.paste(im,(n*650,j*465+35))
  d.text((n*650+12,j*465+8),f'Actual night walking view {j+1} | '+('prior 550 W inferred light' if n==0 else 'selected 120 W inferred light'),fill='white')
proof.save(R/'CP986-night-light-proof-private.jpg',quality=94)
