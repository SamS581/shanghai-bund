"""Actual physical comparison with fixed earlier night state at independent
virtual walking poses. No matched nighttime photos at these camera positions."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-night-1164-actual'
src=p/'north-night-context-1158/raster.out';W,H=768,512;cases=['magnolia-eye-night','central-north-night'];ids={}
with src.open('rb') as f:
 for k in cases:
  ids[k]=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);f.read(W*H*4)
cases=sys.argv[1:] or cases;proof=Image.new('RGB',(1536,540*len(cases)),'#222');dr=ImageDraw.Draw(proof);rows=[]
for i,k in enumerate(cases):
 old=np.asarray(Image.open(d/'magnolia-haze'/f'{k}-oidn.png').convert('RGB'),dtype='f4')/255
 new=np.asarray(Image.open(d/'whole-windows'/f'{k}-oidn.png').convert('RGB'),dtype='f4')/255
 masks={o:ids[k]==o for o in [76,78,82,90,92,110]};m=np.logical_or.reduce(list(masks.values()));grey0=old@np.array([.2126,.7152,.0722]);grey1=new@np.array([.2126,.7152,.0722]);row={'case':k,'pixelsInPriorNorthOnlyEnvelopes':int(m.sum()),'meanLuminancePrior':float(grey0[m].mean()),'meanLuminanceCandidate':float(grey1[m].mean()),'pixelsBrighteningByGTPoint08':int(((grey1-grey0>.08)&m).sum()),'objects':[]}
 for j,w in masks.items():
  if w.any():row['objects'].append({'objectId':j,'projectedPriorPixels':int(w.sum()),'lumaPrior':float(grey0[w].mean()),'lumaCandidate':float(grey1[w].mean())})
 rows.append(row);proof.paste(Image.fromarray((old*255+.5).astype('u1')),(0,540*i));proof.paste(Image.fromarray((new*255+.5).astype('u1')),(768,540*i));dr.text((4,540*i+515),k+' | Magnolia and haze prior',fill='white');dr.text((772,540*i+515),'whole-window lights + fitted crown candidate',fill='white')
suf='-'+cases[0] if len(cases)==1 else ''
proof.save(d/f'comparison-1164{suf}-private.jpg',quality=95)
r={'rows':rows,'limits':'Photometry within prior model-only object envelopes, not full integrated occlusion or real-world alignment. No matched nighttime photographs at exact virtual poses. Visual compare realistic whole windows, crown and foreground; not an accuracy metric.'};(d/f'evaluation-1164{suf}-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
