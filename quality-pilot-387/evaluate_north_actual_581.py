"""Compare six actual new renders to fixed independent-photo regions and
actual eye-height motion view. No fitting or selection based on masks alone."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/north-architecture-581-actual')
rows=[]
o=Image.new('RGB',(1140,3*400),'#141414');d=ImageDraw.Draw(o)
boxes=[{'peace':(135,205,260,320),'bank':(325,215,480,320)},{'peace':(115,190,275,390),'bank':(285,240,445,400)}]
for i,q in enumerate(['holdout-0','holdout-1','day-eye-175']):
 a=Image.open(p/'baseline'/(q+'-oidn.png')).convert('RGB');b=Image.open(p/'candidate'/(q+'-oidn.png')).convert('RGB')
 if i<2:
  ref=Image.open(p/(q+'-ref.jpg')).convert('RGB');R=np.asarray(ref)/255.;A=np.asarray(a)/255.;B=np.asarray(b)/255.
  for name,(x0,y0,x1,y1) in boxes[i].items():
   aa=A[y0:y1,x0:x1];bb=B[y0:y1,x0:x1];rr=R[y0:y1,x0:x1];v0=float(np.abs(aa-rr).mean());v1=float(np.abs(bb-rr).mean());rows.append(dict(case=q,region=name,baselineRGBMAE=v0,candidateRGBMAE=v1,relativeReduction=(v0-v1)/v0))
  ims=[ref,a,b];names=['Reserved whole-photo crop','Baseline actual','Candidate actual']
 else:
  ims=[a,b,b.crop((140,120,480,460))];names=['Previous eye-height day','Candidate eye-height day','Candidate detail crop']
 for j,(im,n) in enumerate(zip(ims,names)):
  im.thumbnail((380,380));o.paste(im,(j*380,i*400));d.text((j*380+4,i*400+383),n,fill='white')
o.save(p/'actual-comparison-private.jpg',quality=93)
report={'cases':rows,'medianRelativeReduction':float(np.median([r['relativeReduction'] for r in rows])),'limits':'Fixed upper architecture/sky rectangles compare identical camera and denoising; scene illumination/vegetation also contributes error. Geometry projection advantage separately measured. Visual day test no independent same-position daytime ground truth.'};(p/'actual-evaluation-public.json').write_text(json.dumps(report,indent=2));print(report)
