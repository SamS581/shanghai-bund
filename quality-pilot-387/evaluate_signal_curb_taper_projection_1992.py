"""Projected tapered curb top against independent source annotations. Existing
road grade retained; terminal transitions inferred. No reserved fitting."""
import numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';g=np.load(O/'lower-plaza-curb-taper-audit-private.npz');f=np.load(O/'lower-plaza-curb-fit-private.npz');Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];m=json.load(open(O/'lower-plaza-curb-reserve-marks-private.json'));x,y,X,Y=m['cropOriginalPixels'];pw,ph=m['previewSize'];P=[]
for t,d,yy in zip(g['along'],g['desiredOffsets'],g['groundY']):
 if not np.isfinite(d):continue
 a=f['ends'][0]*(1-t)+f['ends'][1]*t+f['normal']*d;ok=np.isfinite(yy);a[1]=np.interp(d,g['offsets'][ok],yy[ok])+.13;P.append(a)
P=np.array(P);old=json.load(open(O/'lower-plaza-curb-model-compare-public.json'))['views'];rec=[]
for i in [64,66]:
 q=(P-C[i])@A.T;v=q@K.T;v=v[:,:2]/v[:,2:3];marks=np.array(m['lines'][str(i)],float)*[(X-x)/pw,(Y-y)/ph]+[x,y]
 # point to closest projected line segment, rather than infinite extrapolation
 a=v[:-1];b=v[1:];d=b-a;den=np.maximum((d*d).sum(1),1e-8);f0=np.clip(((marks[:,None,:]-a[None,:,:])*d[None,:,:]).sum(2)/den[None,:],0,1);nearest=a[None,:,:]+f0[:,:,None]*d[None,:,:];err=np.linalg.norm(marks[:,None,:]-nearest,axis=2).min(1)
 rec.append({'reserve':i,'priorModelMedianPxAt1800':next(x for x in old if x['reserve']==i)['currentModel']['medianPxAt1800'],'taperedCurrentGroundCurbMedianPxAt1800':float(np.median(err)),'p90PxAt1800':float(np.percentile(err,90))})
(O/'lower-plaza-curb-taper-projection-public.json').write_text(json.dumps({'limits':'Approximate fixed held-out source curb annotations compared to predicted current-grade tapered curb. Taper endpoints inferred, source central line unchanged. Model diagnostic not survey measurement.','views':rec},indent=2));print(rec,flush=True)
