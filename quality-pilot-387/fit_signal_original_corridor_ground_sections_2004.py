"""Fit continuous ground sections from the original full corridor's
cross-supported source training depth, preserving held-out image exclusion.
Widths are bounded by multi-camera measured lateral support. No automatic
scene or navigation changes."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter,gaussian_filter1d
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-pose-split-private.json'));P=np.array([q['cameraLocalM']for q in D['poses']])[:,[0,2,1]]*[1,-1,1];Q=np.load(R/'original-corridor-measured-ground-private.npz');V=Q['world'];view=Q['view'];assert all(D['poses'][int(j)]['role']=='train' for j in np.unique(view))
station=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:2],axis=0),axis=-1))];tree=cKDTree(V[:,:2]);rec=[]
for i in list(range(0,len(P),3))+([len(P)-1]if (len(P)-1)%3 else []):
 c=P[i,:2];f=P[min(i+3,len(P)-1),:2]-P[max(i-3,0),:2];f/=np.linalg.norm(f);u=np.array([-f[1],f[0]]);K=np.array(tree.query_ball_point(c,12.5),int);p=V[K];d=p[:,:2]-c;x=d@f;y=d@u;valid=(abs(x)<6)&(abs(y)<9);K=K[valid];p=p[valid];x=x[valid];y=y[valid]
 core=(abs(x)<5)&(abs(y)<4.5)
 if core.sum()<100:continue
 z0=float(np.median(p[core,2]));valid=core&(abs(p[:,2]-z0)<.42);x0=x[valid];y0=y[valid];z=p[valid,2]
 A=np.c_[x0,y0,np.ones(len(x0))];w=np.ones(len(z))
 for _ in range(6):
  coef=np.linalg.lstsq(A*w[:,None]**.5,z*w**.5,rcond=None)[0];res=np.abs(A@coef-z);w=np.minimum(1,.12/np.maximum(res,.02))
 res=abs(A@coef-z);inl=res<.15;vis=len(np.unique(view[K][valid][inl]));span=np.ptp(np.c_[x0[inl],y0[inl]],axis=0) if inl.any() else np.zeros(2);qual=bool(inl.sum()>120 and vis>=4 and span[0]>6 and span[1]>5 and np.median(res[inl])<.09 and max(abs(coef[:2]))<.10)
 if not qual:continue
 # Measure lateral support on the same fitted ground surface; stop at
 # first sustained gap rather than extrapolate across the waterfront.
 valid2=(abs(x)<5.5)&(abs(p[:,2]-(coef[0]*x+coef[1]*y+coef[2]))<.16)
 bins=np.arange(-9.,9.01,.5);ok=[]
 for a,b in zip(bins[:-1],bins[1:]):
  t=valid2&(y>=a)&(y<b);ok.append(bool(t.sum()>=28 and len(np.unique(view[K][t]))>=3))
 ok=np.asarray(ok);# close isolated one-bin gaps only between measured neighbors
 ok[1:-1]|=ok[:-2]&ok[2:]
 mid=np.searchsorted(bins,0)-1
 if not ok[mid] or not ok[mid+1]:continue
 l=mid;h=mid+1
 while l>0 and ok[l-1]:l-=1
 while h<len(ok)-1 and ok[h+1]:h+=1
 left=float(max(-7.,bins[l]+.3));right=float(min(7.,bins[h+1]-.3))
 if right-left<3.0:continue
 rec.append(dict(poseRow=int(i),station=float(station[i]),center=c.tolist(),forward=f.tolist(),side=u.tolist(),plane=coef.tolist(),qualified=True,left=left,right=right,sourceViews=vis,inliers=int(inl.sum()),medianResidualM=float(np.median(res[inl])),measuredSpan=span.tolist()))
assert rec
# Keep full route diagnostic; exact interpolated mesh is intentionally deferred.
out=dict(poses=len(P),routeLengthM=float(station[-1]),qualifiedSections=len(rec),totalAttempted=len(range(0,len(P),3))+int(bool((len(P)-1)%3)),medianSectionResidualM=float(np.median([q['medianResidualM']for q in rec])),medianMeasuredWidthM=float(np.median([q['right']-q['left']for q in rec])),maxQualifiedGapM=float(np.max(np.diff([q['station']for q in rec]))),sections=rec,limits='Source-supported ground plane strip candidate; physical scene alignment/navigation and independent actual holdout image tests still required. Width is conservative source support, not legal or full surveyed sidewalk edge.')
(R/'original-corridor-ground-section-fits-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='sections'},flush=True)
im=Image.new('RGB',(800,530),'#222');g=ImageDraw.Draw(im);lo=P[:,:2].min(0)-15;hi=P[:,:2].max(0)+15;scale=min(750/(hi[0]-lo[0]),470/(hi[1]-lo[1]));o=np.array([400,270]);mid=(lo+hi)/2
def pix(x):return (x-mid)*scale*[1,-1]+o
g.line([tuple(a)for a in pix(P[:,:2])],fill='gray',width=2)
for q in rec:
 c=np.array(q['center']);u=np.array(q['side']);a,b=pix(np.stack([c+u*q['left'],c+u*q['right']]));g.line([tuple(a),tuple(b)],fill='#62d6ab',width=3)
g.text((8,7),'Source-supported local cross sections; no scene changes',fill='white');im.save(R/'original-corridor-ground-section-review-private.jpg',quality=93)
