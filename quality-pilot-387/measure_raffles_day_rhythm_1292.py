"""Recover actual horizontal facade rhythm from fixed source UV support.
Periodogram of median row luminance and support density over physical
height. Published 50 stories is prior, not assumed periodic measurement.
Compute source-facing day material palette and facade details for unknown
faces. No reserve image colors read."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/north-context-mapillary-1214/aia-raffles-day-1287/day-atlas-1291');J=json.load(open(p/'atlas-1291-public.json'));R=[];F=np.arange(38,71,.25)
for z in J['rows']:
 a=np.asarray(Image.open(p/z['file']).convert('RGBA'),'f4')/255;m=a[...,3]>.5;H,W=m.shape;lum=a[...,:3]@np.array([.2126,.7152,.0722]);n=m.sum(1);valid=n>=max(5,int(W*.08));y=np.full(H,np.nan);y[valid]=(lum*m).sum(1)[valid]/n[valid];t=(np.arange(H)+.5)/H
 if valid.sum()<170:continue
 v=np.interp(t,t[valid],y[valid]);trend=gaussian_filter1d(v,35);r=(v-trend)*valid*np.sqrt(np.maximum(n,1)/max(n.max(),1));support=n/max(n.max(),1);s=(support-gaussian_filter1d(support,35))*valid
 amp=[]
 for k in F:
  osc=np.exp(-2j*np.pi*k*t);amp.append(float(abs((r*osc).sum())+.18*abs((s*osc).sum())))
 k=int(np.argmax(amp));freq=float(F[k]);R.append({'tower':z['tower'],'face':z['face'],'heightRowsWithSupport':int(valid.sum()),'mostLikelyRepeatCount':freq,'periodM':263/freq,'periodogramPeakToMedian':float(amp[k]/max(np.median(amp),1e-8))})
 print(z['tower'],z['face'],freq,263/freq,flush=True)
vals=[x['mostLikelyRepeatCount']for x in R if x['periodogramPeakToMedian']>1.4];rep={'rows':R,'medianDetectedRepeats':float(np.median(vals)) if vals else None,'publishedFloorCount':50,'limits':'Partial view fixed geometry and approximate camera fit, some masks encode disagreement at horizontal mullions. Detected rhythm indicates repeated facade bands; not independent exact story count. User-facing texture material may use published 50 floors with source observed subdivision/reflectance.'};(p/'rhythm-1292-public.json').write_text(json.dumps(rep,indent=2));print(rep)
