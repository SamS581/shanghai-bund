"""Calibrate physical day stone color response from isolated actual Cycles
neutral swatch ramp, independently test colored swatches before estimating
source-training light/dark albedo. No scene appearance reserve used."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336');d=p/'swatch-1392';R=json.load(open(d/'scene-1392-public.json'));A=np.asarray(Image.open(d/'swatches-1392.png').convert('RGB'),'f4')/255;rows=R['rows'];values=[]
for r in rows:
 x,y=r['pixelCenterXY'];c=np.median(A[y-16:y+16,x-16:x+16].reshape(-1,3),axis=0);values.append(c);r['renderedSRGB']=c.tolist()
I=np.array([r['linearBaseColor'] for r in rows]);O=np.asarray(values);T=np.array([r['role']=='fit' for r in rows]);assert np.all(np.diff(O[T],axis=0)>0),O[T]
def predict(x):return np.array([np.interp(x[i],I[T,i],O[T,i]) for i in range(3)])
err=abs(np.array([predict(x) for x in I[~T]])-O[~T]);mean=float(err.mean());mx=float(err.max());qualified=bool(mean<.025 and mx<.065)
source=json.load(open(p/'material-1338/material-1338-public.json'))['materials'];out={}
for k,t in source.items():
 c=np.asarray(t['medianSourceRGB']);a=np.array([np.interp(c[i],O[T,i],I[T,i]) for i in range(3)]);out[k]={'sourceMedianSRGB':c.tolist(),'candidateLinearAlbedo':a.tolist(),'predictedSRGB':predict(a).tolist()}
rep={'qualifiedIndependentColoredSwatches':qualified,'reserveMeanRGBError':mean,'reserveMaxRGBError':mx,'candidateColors':out,'rows':rows,'limits':'Actual isolated world+sun PBR render, source training native stone median radiance. Local occlusion and indirect light excluded; no holdout color used. Candidate albedo only, actual independent route appearance comparisons required.'};(d/'albedo-1392-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
