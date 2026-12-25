"""Topiary row re-fit from measured high low-vegetation returns relative
to the separately fitted stone seating ledge. Not a botanical species scan.
Avoid extending modeled vegetative volume in front of the seat."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
p=Path('quality-pilot-387/central-garden-747');D=np.load(p/'edge-points-private.npz');P,L,C,R=[D[k] for k in ['points','label','camera','relative']];pr=np.load(p/'seat-profile-748-private.npz')['profile'];z=P[:,2];x=P[:,0];y=P[:,1];front=np.interp(z,pr[:,0],pr[:,1]);g=np.interp(z,pr[:,0],pr[:,2]);dx=x-front;dy=y-g
s=(z>-10)&(z<76)&(L==8)&(dx<-.65)&(dx>-3.2)&(dy>.55)&(dy<1.6);p0=P[s];c=C[s];D0=np.c_[dx[s],dy[s]]
# Use camera presence in 0.25m x/z grid, not raw point count.
v=np.floor(np.c_[p0[:,2],D0[:,0]]/.25).astype('i4');a=np.unique(np.c_[v,c],axis=0);uv,n=np.unique(a[:,:2],axis=0,return_counts=True);keep=n>=3;cells=uv[keep]*.25+.125;weight=np.minimum(n[keep],10)
bins=np.arange(-10,76.25,.25);hist=np.histogram(cells[:,0],bins,weights=weight)[0];smooth=gaussian_filter1d(hist.astype(float),1.2);peak,_=find_peaks(smooth,distance=6,prominence=5,height=8)
rows=[]
for j in peak:
 zc=float((bins[j]+bins[j+1])/2);q=abs(p0[:,2]-zc)<.8;cam=np.unique(c[q])
 if q.sum()<30 or len(cam)<3:continue
 xmed=float(np.median(p0[q,0]));front0=float(np.interp(zc,pr[:,0],pr[:,1]));ground0=float(np.interp(zc,pr[:,0],pr[:,2]));top=float(np.clip(np.percentile(p0[q,1],85),ground0+.8,ground0+1.5));rad=float(np.clip(np.percentile(abs(p0[q,2]-zc),72)+.23,.62,.94));xr=rad*.86
 # always clear seat rear; center is at least one radius west of coping.
 center=min(xmed,front0-.55-xr-.08);h=float(np.clip(top-(ground0+.20),.62,1.25))
 rows.append({'centerXZ':[center,zc],'radiusM':rad,'heightM':h,'topY':top,'independentCameras':len(cam),'samples':int(q.sum()),'rawCenterX':xmed,'rearCopingClearanceM':float(front0-.55-(center+xr))})
rep={'rows':rows,'count':len(rows),'rawSupportedVegetationPoints':int(s.sum()),'observedCells3View':len(cells),'medianCameras':float(np.median([q['independentCameras'] for q in rows])) if rows else None,'limits':'Round shrub analogues from local measured vegetation heights and longitudinal density peaks, shifted only as needed to avoid the newly fitted seat. Gaps not filled by invented plant locations.'};(p/'row-750-private.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'});print([(q['centerXZ'][1],round(q['topY']-np.interp(q['centerXZ'][1],pr[:,0],pr[:,2]),2)) for q in rows])
