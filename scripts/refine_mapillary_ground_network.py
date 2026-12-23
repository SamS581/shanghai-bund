"""Joint near-ground / far-architecture pose experiment.
Ground matches from rectified public 360° panoramas are not automatically
truth: robust plane consensus, constrained slope and held-out track
validation are required. Report only accepted/refused results."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
p=argparse.ArgumentParser();p.add_argument('candidates',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
poses=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses']+json.load(open('data/reconstruction/mapillary-2026-intermediate.json'))['poses']
poses=sorted(poses,key=lambda v:-v['cameraLocalM'][2]);ids=[v['id'] for v in poses];C=np.array([v['cameraLocalM'] for v in poses]);R=np.array([v['rotationCameraToWorld'] for v in poses])
far=json.load(open('data/reconstruction/mapillary-2026-sparse.json'))['threeViewTracks']
cand=json.load(open(a.candidates))['candidateMatches'];X=np.array([q['xyz'] for q in cand]);rng=np.random.default_rng(2026);best=None
for _ in range(5000):
 q=X[rng.choice(len(X),3,replace=False)];n=np.cross(q[1]-q[0],q[2]-q[0]);n=n/max(np.linalg.norm(n),1e-9)
 if n[1]<0:n=-n
 if n[1]<.975:continue
 b=n@q[0];err=abs(X@n-b);good=err<.16
 if good.sum()<15:continue
 score=(int(good.sum()),-float(np.median(err[good])))
 if best is None or score>best[0]:best=(score,good,n,b)
if best is None:raise RuntimeError('No provisional ground plane consensus')
_,good,n,b=best;ground=[q for q,k in zip(cand,good) if k]
gX=np.array([v['xyz'] for v in ground]);fX=np.array([t['xyz'] for t in far])
gobs=[[(ids.index(i),np.array(p)) for i,p in zip(t['views'],t['pixels'])] for t in ground]
fobs=[[(ids.index(o['capture']),np.array(o['pixel'])) for o in t['observations']] for t in far]
gHold=np.sort(rng.choice(len(ground),max(8,len(ground)//5),replace=False));gTrain=np.setdiff1d(np.arange(len(ground)),gHold)
fHold=np.sort(rng.choice(len(far),12,replace=False));fTrain=np.setdiff1d(np.arange(len(far)),fHold)
plane0=np.array([-.01,-.09,np.median(gX[:,1]+.01*gX[:,0]+.09*gX[:,2])])
limitLow=np.array([-.07,-.19,.5]);limitHigh=np.array([.07,.04,5.0])
# Ground point parameterization is x/z within a common plane, not 3D free.
def plane(uv,p):
 return np.stack([uv[...,0],p[0]*uv[...,0]+p[1]*uv[...,1]+p[2],uv[...,1]],-1)
def project(x,i,cs,rs):
 d=(x-cs[i])@rs[i];d=d/np.linalg.norm(d,axis=-1,keepdims=True);return np.stack([(np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*2048/(2*np.pi),np.arccos(np.clip(d[...,1],-1,1))*1024/np.pi],-1)
def err(x,i,px,cs,rs):
 delta=project(x,i,cs,rs)-px;delta[...,0]=(delta[...,0]+1024)%2048-1024;return delta
def poses_of(q):
 cs=C.copy();rs=R.copy()
 for i in range(1,5):
  j=(i-1)*6;cs[i]+=q[j:j+3];rs[i]=Rotation.from_rotvec(q[j+3:j+6]).as_matrix()@R[i]
 return cs,rs,q[24:27]
offset=27;foffset=offset+2*len(gTrain)
grows=[(j,i,px) for j,t in enumerate(gTrain) for i,px in gobs[t]]
frows=[(j,i,px) for j,t in enumerate(fTrain) for i,px in fobs[t]]
def residual(q):
 cs,rs,pl=poses_of(q);gg=plane(q[offset:foffset].reshape(-1,2),pl);ff=q[foffset:].reshape(-1,3)
 ge=np.concatenate([err(gg[j],i,px,cs,rs) for j,i,px in grows]);fe=np.concatenate([err(ff[j],i,px,cs,rs) for j,i,px in frows])
 prior=q[:24].reshape(4,6)/[.4,.4,.55,.008,.008,.008]
 return np.r_[ge,fe,prior.ravel(),(pl[:2]-plane0[:2])/.055]
N=2*(len(grows)+len(frows))+26;V=foffset+3*len(fTrain);jac=lil_matrix((N,V),dtype=int)
for k,(j,i,px) in enumerate(grows):
 row=slice(2*k,2*k+2)
 if i:jac[row,(i-1)*6:i*6]=1
 jac[row,24:27]=1;jac[row,offset+j*2:offset+j*2+2]=1
for k,(j,i,px) in enumerate(frows):
 row=slice(2*(k+len(grows)),2*(k+len(grows))+2)
 if i:jac[row,(i-1)*6:i*6]=1
 jac[row,foffset+j*3:foffset+j*3+3]=1
for i in range(24):jac[2*(len(grows)+len(frows))+i,i]=1
jac[-2,24]=1;jac[-1,25]=1
q0=np.r_[np.zeros(24),plane0,gX[gTrain][:,[0,2]].ravel(),fX[fTrain].ravel()]
lo=np.r_[np.tile([-.8,-.8,-1.0,-.02,-.02,-.02],4),limitLow,np.full(V-27,-np.inf)]
hi=np.r_[np.tile([.8,.8,1.0,.02,.02,.02],4),limitHigh,np.full(V-27,np.inf)]
fit=least_squares(residual,q0,jac_sparsity=jac.tocsr(),bounds=(lo,hi),loss='soft_l1',f_scale=1.1,x_scale='jac',max_nfev=160)
cs,rs,pl=poses_of(fit.x)
def eval_hold(c,r,p):
 gg=[];ff=[]
 for j in gHold:
  obs=gobs[j];x=least_squares(lambda q:np.concatenate([err(plane(q,p),i,px,c,r) for i,px in obs]),gX[j,[0,2]],loss='soft_l1',f_scale=1.2).x
  gg.append(max(np.linalg.norm(err(plane(x,p),i,px,c,r)) for i,px in obs))
 for j in fHold:
  obs=fobs[j];x=least_squares(lambda q:np.concatenate([err(q,i,px,c,r) for i,px in obs]),fX[j],loss='soft_l1',f_scale=1.2).x
  ff.append(max(np.linalg.norm(err(x,i,px,c,r)) for i,px in obs))
 return {'groundMedianMaxPx':float(np.median(gg)),'groundMaxPx':float(max(gg)),'farMedianMaxPx':float(np.median(ff)),'farMaxPx':float(max(ff))}
before=eval_hold(C,R,plane0);after=eval_hold(cs,rs,pl)
adopt=after['groundMedianMaxPx']<1.5 and after['groundMedianMaxPx']<before['groundMedianMaxPx']*.8 and after['farMedianMaxPx']<.8 and abs(pl[0])<.065
result={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','candidateTracks':len(cand),'provisionalPlaneInliers':len(ground),'groundTrain':len(gTrain),'groundHoldout':len(gHold),'farTrain':len(fTrain),'farHoldout':len(fHold),'initial':before,'refined':after,'planeYXZ':pl.tolist(),'accepted':bool(adopt),'poses':[{'id':v['id'],'cameraLocalM':cs[i].tolist(),'rotationCameraToWorld':rs[i].tolist(),'shiftM':float(np.linalg.norm(cs[i]-C[i]))} for i,v in enumerate(poses)],'limits':'Plane inliers selected by preliminary geometric consensus; independent held-out track observations not included in joint optimization. Relative, assumed datum. Ground plane fit is rejected unless both near and far holdouts improve sufficiently.'}
a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='poses'},indent=2))
