"""Independent feature tracks for the missing northern city horizon.
Training-only 3D fit, reserved photos only for error testing; no faces or
foreground dynamic objects. Results are source-dependent and kept private."""
import json,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,maximum_filter,map_coordinates
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))}
train=[i for i,v in cs.items()if v['part']=='training'];reserve=[i for i,v in cs.items()if v['part']=='reserve']
P={};D={}
# CPU-only normalized corner descriptors. No dependency download. Multi-scale
# gradients and normalized intensity patches preserve facade corners.
for i,q in cs.items():
 im=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('L'),dtype=np.float32)/255
 sm=gaussian_filter(im,.8);dy,dx=np.gradient(sm);a=gaussian_filter(dx*dx,1.3);b=gaussian_filter(dy*dy,1.3);c=gaussian_filter(dx*dy,1.3);h=a*b-c*c-.045*(a+b)**2
 h[:12,:]=0;h[295:,:]=0;h[:,:12]=0;h[:,-12:]=0
 mask=(h==maximum_filter(h,size=7))&(h>max(np.quantile(h[:295],.96),1e-8));ys,xs=np.where(mask);keep=np.argsort(h[ys,xs])[-4500:];ys=ys[keep];xs=xs[keep];pts=np.stack([xs,ys],-1);desc=[]
 y0,x0=np.meshgrid(np.arange(-8,9,2),np.arange(-8,9,2),indexing='ij')
 for x,y in pts:
  patches=[]
  for s in (.85,1.2):
   patch=map_coordinates(sm,[y+y0.ravel()*s,x+x0.ravel()*s],order=1);patch=(patch-patch.mean())/(patch.std()+.008);patches.append(patch)
  d=np.concatenate(patches);d/=max(np.linalg.norm(d),1e-6);desc.append(d)
 P[i]=pts.astype(float);D[i]=np.array(desc)
def ray(i,p):
 q=cs[i];v=np.r_[(p-np.array(q['principal']))/q['focalPx'],1.]@np.array(q['cameraFrame']);return v/np.linalg.norm(v)
def project(i,x):
 q=cs[i];v=(x-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]
def fit(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,p in obs:
  v=ray(i,p);M=np.eye(3)-np.outer(v,v);A+=M;b+=M@C[i]
 X=np.linalg.lstsq(A,b,rcond=None)[0]
 def err(x):return np.concatenate([project(i,x)[0]-p for i,p in obs])
 rr=least_squares(err,X,loss='soft_l1',f_scale=1.5,max_nfev=25)
 X=rr.x;e=np.array([np.linalg.norm(project(i,X)[0]-p)for i,p in obs]);depth=np.array([project(i,X)[1]for i,p in obs])
 return X,e,depth
parent={}
def root(a):
 if a not in parent:parent[a]=a
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
pair=[]
for k,i in enumerate(train):
 for j in train[k+1:]:
  ds,nn=cKDTree(D[j]).query(D[i],k=2);rs,rn=cKDTree(D[i]).query(D[j],k=2);n=0
  baseline=C[j]-C[i]
  for k,(d0,d1) in enumerate(ds):
   l=nn[k,0]
   if d0>=.84*d1 or rn[l,0]!=k or rs[l,0]>=.84*rs[l,1]:continue
   v=ray(i,P[i][k]);w=ray(j,P[j][l]);o=np.cross(v,w);epi=abs(baseline@o)/max(np.linalg.norm(np.cross(baseline,v)),1e-8)
   if epi*cs[j]['focalPx']>4:continue
   p,q=(i,k),(j,l);parent[root(p)]=root(q);n+=1
  pair.append([i,j,n])
groups={}
for key in list(parent):groups.setdefault(root(key),[]).append(key)
out=[]
for obs0 in groups.values():
 if len(obs0)<3 or len({i for i,k in obs0})!=len(obs0):continue
 obs=[(i,P[i][k])for i,k in obs0];X,e,z=fit(obs)
 if z.min()<120 or z.max()>3000 or X[1]<5 or X[1]>350 or e.max()>4 or np.median(e)>2.0:continue
 # Reserved pixels require both descriptor correspondence and reprojection agreement.
 hold=[]
 for j in reserve:
  pred,depth=project(j,X)
  if depth<120 or pred[0]<0 or pred[0]>1499 or pred[1]<0 or pred[1]>294:continue
  # Candidate nearest source descriptor in a 12 px local window.
  near=np.flatnonzero(np.linalg.norm(P[j]-pred,axis=1)<12)
  if len(near)==0:continue
  ref=D[obs0[0][0]][obs0[0][1]];ds=np.linalg.norm(D[j][near]-ref,axis=1);k=near[np.argmin(ds)]
  if ds.min()>.7:continue
  err=np.linalg.norm(P[j][k]-pred)
  hold.append([j,float(err)])
 if len(hold)<1 or np.median([v[1]for v in hold])>5:continue
 out.append(dict(world=X.tolist(),trainingPixelError=e.tolist(),trainRows=[i for i,k in obs0],reservedError=hold))
stats=dict(trainFeatures={i:len(P[i])for i in train},pairMatches=pair,tracks=len(out),medianTrainingPx=float(np.median([v for q in out for v in q['trainingPixelError']]))if out else None,medianReservePx=float(np.median([v[1]for q in out for v in q['reservedError']]))if out else None,limits='Feature-only geometry candidates, no building reconstruction selected; 120–3000m source depth gate.')
(R/'northern-missing-skyline-tracks-private.json').write_text(json.dumps(dict(stats=stats,tracks=out)));print(json.dumps(stats,indent=2))
