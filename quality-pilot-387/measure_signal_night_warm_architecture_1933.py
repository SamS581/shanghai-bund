"""Approximate observed warm historic façade color from nearby night source photos.
No exact viewpoint or photometric calibration; use only training appearance ranges.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-day-night-source-audit-1689/acquired-lighting-private';O=J/'signal-night-city-lighting-1927'
rows=[]
for p in sorted(A.glob('night-*.jpg')):
 if 'contact' in p.name:continue
 if any(k in p.name for k in ('812503328459109','1383524103208155')):continue # appearance reserves
 im=Image.open(p).convert('RGB');im.thumbnail((1008,756));a=np.asarray(im,dtype=float)/255.;h,w=a.shape[:2];z=a[int(h*.23):int(h*.52),:int(w*.37)]
 r,g,b=z.transpose(2,0,1);lum=.2126*r+.7152*g+.0722*b
 # Exclude darkness, neutral sky and green foliage; select visibly amber facade highlights.
 mask=(r>.48)&(g>.31)&(r>g*1.09)&(g>b*1.20)&(b<.74)&(lum>.39)
 if mask.sum()<35:continue
 rgb=z[mask];ratio=rgb/np.maximum(rgb[:,:1],1e-5);rows.append({'eligibleWarmPixels':int(mask.sum()),'RGBMedian':np.median(rgb,axis=0).tolist(),'normalizedRGBMedian':np.median(ratio,axis=0).tolist(),'luma10_50_90':np.percentile(lum[mask],[10,50,90]).tolist()})
assert len(rows)>=3
rat=np.median([q['normalizedRGBMedian']for q in rows],axis=0);lin=np.where(rat<=.04045,rat/12.92,((rat+.055)/1.055)**2.4)
rep={'limits':'Near-location visual appearance measurement, not same building identification, absolute illuminance, source-camera registration, or inherent material reflectance. Warm-color subset only; not independent comparison. Use for plausible night shader lighting color while preserving original physical geometry.','sourceCount':len(rows),'reservedAppearanceImagesExcluded':2,'sourceBands':rows,'medianNormalizedDisplayRGB':rat.tolist(),'approxLinearMultiplier':lin.tolist()}
(O/'nearby-warm-architecture-color-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
