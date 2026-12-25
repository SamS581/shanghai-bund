"""Recover lower cover and irregular shrub mass from training geometry
behind the measured stone seat. Only 3+-camera supported cells are
instanced. The continuous bed under the existing plants is inferred."""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');q=p/'central-garden-747';D=np.load(q/'edge-points-private.npz');P,L,C,R=[D[k] for k in ['points','label','camera','relative']];pr=np.load(q/'seat-profile-748-private.npz')['profile'];z=P[:,2];f=np.interp(z,pr[:,0],pr[:,1]);g=np.interp(z,pr[:,0],pr[:,2]);dx=P[:,0]-f;dy=P[:,1]-g;s=(z>=-10)&(z<=76)&(dx<-.62)&(dx>-3.5)&(dy>.12)&(dy<1.45)&(L==8);X=P[s];c=C[s];d=dy[s];keys=np.floor(X[:,[0,2]]/.45).astype('i4');u,inv=np.unique(keys,axis=0,return_inverse=True);ids=np.argsort(inv);B=np.r_[0,np.cumsum(np.bincount(inv))];rows=[]
for i,v in enumerate(u):
 J=ids[B[i]:B[i+1]];n=len(np.unique(c[J]))
 if n<3 or len(J)<7:continue
 x,y,z=np.median(X[J],axis=0);g0=np.interp(z,pr[:,0],pr[:,2]);f0=np.interp(z,pr[:,0],pr[:,1]);h=float(np.clip(np.percentile(X[J,1]-g0,80),.22,1.38));rad=.31
 if x+rad>f0-.56:continue
 rows.append([float(x),float(z),float(g0),h,n,len(J)])
A=np.array(rows);np.savez_compressed(q/'low-cover-756-private.npz',rows=A)
# Bed width derived by upper quantile of vegetation cell positions. Use
# short interpolation within fitted region; footprint's rear limit is approximate.
Z=pr[:,0];D0=[]
for z in np.arange(-10,77,4):
 s=abs(A[:,1]-z)<3.5
 if s.sum()<4:continue
 f0=np.interp(A[s,1],pr[:,0],pr[:,1]);w=float(np.clip(np.percentile(f0-A[s,0],90)+.35,1.65,3.2));D0.append([float(z),w])
a=np.array(D0);w=np.interp(Z,a[:,0],a[:,1]);from scipy.ndimage import gaussian_filter1d
w=gaussian_filter1d(w,2.5);np.savez_compressed(q/'bed-width-756-private.npz',z=Z,width=w)
r={'supportedCoverCells':len(A),'observedPoints':int(s.sum()) if False else len(X),'medianIndependentCameras':float(np.median(A[:,4])),'bedWidthRangeM':[float(w.min()),float(w.max())],'limits':'Physical low-cover positions from multi-view measured vegetation; continuous soil/grass bed footprint inferred within observed rear extent. No exact planting type or ground elevation survey.'};(q/'low-cover-756-public.json').write_text(json.dumps(r,indent=2));print(r)
