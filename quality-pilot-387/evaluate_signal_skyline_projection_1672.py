"""Compute fixed source65-mask and entire upper-frame errors in raw actual
rendered camera frames. Candidate-reserve sources 62/70 were not used
for this texture but are not independent of the earlier scene pipeline."""
from PIL import Image
from pathlib import Path
import numpy as np,json
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-skyline-projection-1672';A=J/'signal-far-bank-planting-1671';S=J/'signal-river-source-reference-1669';W=J/'signal-water-calibration-1670'
m=np.asarray(Image.open(O/'source65-skyline-alpha-private.png').resize((900,600)))[:,:,3]>180;m[345:]=False;allm=np.indices(m.shape)[0]<345
r=json.load(open(O/'skyline-projected-render-public.json'));rows=[]
for i in (65,62,70):
 ref=np.asarray(Image.open(S/f'source{i}-river-private.jpg').convert('RGB')).astype(float);base=A/f'source{i}-planting-dusk.png'
 if not base.exists():base=W/f'source{i}-F-full.png'
 x=np.asarray(Image.open(base).convert('RGB')).astype(float);y=np.asarray(Image.open(O/f'source{i}-projected-dusk.png').convert('RGB')).astype(float)
 e0=np.abs(ref-x).mean(2);e1=np.abs(ref-y).mean(2)
 for name,q in [('source65-fixed-skyline-mask',m),('entire-upper-skyline-frame',allm)]:
  d0=float(e0[q].mean()/255);d1=float(e1[q].mean()/255);rows.append({'sourceCamera':i,'region':name,'pixels':int(q.sum()),'baselineMeanAbsoluteRGB':d0,'candidateMeanAbsoluteRGB':d1,'relativeReduction':1-d1/d0})
r['diagnosticFixedMaskMetrics']=rows;(O/'skyline-projected-render-public.json').write_text(json.dumps(r,indent=2))
