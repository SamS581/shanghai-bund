"""Measure directional local water texture correlation from source-only
photography, including a current night river photo and multiple calibrated
dusk captures. Ratios describe image-space ripple appearance, not a measured
world-wave wavelength or exact radiometry."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'water-texture-967';d.mkdir(exist_ok=True)
def stats(im,mask=None):
 a=np.asarray(im.convert('RGB'),float)/255
 y=a@np.array([.2126,.7152,.0722]);hp=y-gaussian_filter(y,5)
 if mask is None:mask=np.ones_like(y,dtype=bool)
 else:mask=np.asarray(mask,dtype=bool)
 # Correlation of demeaned high-frequency luminance at fixed integer lag.
 def ac(axis):
  v=[]
  for s in range(1,16):
   x=(slice(None),slice(s,None)) if axis==1 else (slice(s,None),slice(None))
   z=(slice(None),slice(None,-s)) if axis==1 else (slice(None,-s),slice(None))
   m=mask[x]&mask[z]
   if m.sum()<200:v.append(float('nan'));continue
   u=hp[x][m];w=hp[z][m];u-=u.mean();w-=w.mean()
   v.append(float((u*w).mean()/max(np.sqrt((u*u).mean()*(w*w).mean()),1e-8)))
  # positive autocorrelation's integrated scale (subpixel lower bound)
  first=next((i for i,q in enumerate(v) if not np.isfinite(q) or q<=0),len(v))
  return v,float(1+sum(v[:first]))
 x,lx=ac(1);y0,ly=ac(0)
 return {'validPixels':int(mask.sum()),'horizontalPositiveCorrLengthPx':lx,'verticalPositiveCorrLengthPx':ly,'horizontalToVerticalRatio':lx/ly,'horizontalAC':x,'verticalAC':y0,'lumaP10P50P90':[float(v) for v in np.quantile(y[mask],[.1,.5,.9])],'hpStd':float(hp[mask].std())}
rows=[]
# #3 photo evidence: boat-view water below lit opposite quay, no sky/people.
im=Image.open(p/'night-new-960/dvtor-2026-3.jpg').convert('RGB').resize((1800,785))
for a,b in [(100,350),(550,800),(900,1150),(1250,1500)]:
 for y in [610,680]:
  box=(a,y,b,y+75);v=stats(im.crop(box));rows.append({'role':'public night observation','sourceRegion1800':box,**v})
# Native route prepared water masks; choose all 12 evenly spaced training nodes.
root=p/'skyline-route-525';m=json.load(open(root/'manifest-private.json'))['sources'];sel=m[::12]
for q in sel:
 assert q['role']=='train'
 a=Image.open(root/(q['sourceId']+'-water.webp')).convert('RGBA');x=np.asarray(a)
 # Select lower-water regions, avoiding rail/boats via original alpha.
 H,W=x.shape[:2]
 for y in [int(H*.82),int(H*.90)]:
  box=(int(W*.32),y,int(W*.68),min(H,y+100));c=a.crop(box);alpha=np.asarray(c)[...,3]>220
  if alpha.mean()<.50:continue
  rows.append({'role':'dusk train','stationM':q['C'][2],'region':box,**stats(c,alpha)})
for key in ['public night observation','dusk train']:
 r=[q['horizontalToVerticalRatio'] for q in rows if q['role']==key];print(key,len(r),np.median(r) if r else None)
report={'rows':rows,'medianRatios':{k:float(np.median([q['horizontalToVerticalRatio'] for q in rows if q['role']==k])) for k in sorted({q['role'] for q in rows})},'limits':'Image-space local correlation after high-pass filtering; perspective and exposure dependent, no measured water world-scale spectral shape. Use as visual/statistical diagnostic for a physical material candidate.'}
(d/'source-water-967-public.json').write_text(json.dumps(report,indent=2))
