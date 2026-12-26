"""Estimate full lantern head extent using three native training silhouettes
and already calibrated 1140 camera geometry. Retain shaft geolocation,
explicitly separate geometry-control pose dependence from independent
whole-photo appearance reserve testing."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/near-lamp-stone-1320';A=json.load(open(d/'measure-1320-public.json'));Q=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));L=next(q for q in json.load(open(p/'rail-lamp-anchors-497.json')) if q['name']=='lamp pole.006');lo,hi=np.array(L['lo']),np.array(L['hi']);x=(lo[0]+hi[0])/2;z=-(lo[1]+hi[1])/2;shaft=float(hi[2]);rows=[]
for r in A['rows']:
 i=str(r['sourceIndex']);q=Q[i];C=np.array(q['C']);R=np.array(q['R']);fx,fy,cx,cy=np.array(q['Knormalized'])*[1536,1152,1536,1152]
 def uv(y):
  P=np.array([x,float(y),z]);a=(P-C)@R.T;return np.array([fx*a[0]/a[2]+cx,fy*a[1]/a[2]+cy]),a[2]
 def solve(y):
  return float(least_squares(lambda a:[uv(a[0])[0][1]-y],[shaft+.30],bounds=([shaft-.7],[shaft+1.3])).x[0])
 y0=solve(r['headTopBottomNativeY'][1]);y1=solve(r['headTopBottomNativeY'][0]);h=y1-y0;mid=(y1+y0)/2;proj,D=uv(mid);width=float(r['headWidthNativePx']*D/fx);err=float(abs(proj[0]-r['headCenterNativeX']))
 rows.append({'sourceIndex':int(i),'heightM':h,'widthM':width,'bottomRelativeToShaftTopM':y0-shaft,'topRelativeToShaftTopM':y1-shaft,'horizontalCenterResidualPx':err,'sourcePoseQualified':q['qualifiedCandidate']})
 print(rows[-1],flush=True)
ok=[q for q in rows if q['sourcePoseQualified'] and q['horizontalCenterResidualPx']<19 and .3<q['heightM']<1.0 and .20<q['widthM']<.65];assert len(ok)>=2,len(ok)
rep={'rows':rows,'candidateHeightM':float(np.median([q['heightM'] for q in ok])),'candidateWidthM':float(np.median([q['widthM'] for q in ok])),'medianBottomRelativeToShaftTopM':float(np.median([q['bottomRelativeToShaftTopM'] for q in ok])),'medianTopRelativeToShaftTopM':float(np.median([q['topRelativeToShaftTopM'] for q in ok])),'limits':'Height/width inferred from observed training silhouette at approximately recalibrated physical camera. Lamp center used in 1140 pose controls, so absolute dimensions not independently surveyed. Source camera/geometry already calibrated; independent heldout photo appearance and translated views required.'};(d/'profile-1321-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
