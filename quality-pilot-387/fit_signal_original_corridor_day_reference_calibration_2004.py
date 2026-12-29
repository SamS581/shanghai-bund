"""Attempt fixed day-camera registration to frozen dusk 3D architecture
tracks using actual SIFT feature matches. Use two authorized daylight training
references only; separate day photo reserved for appearance. No private EXIF
GPS/heading consulted. Fit PnP with known 24 mm equivalent focal length and
reserved matched-track check; reject insufficient/inconsistent matches.
"""
import json,numpy as np,cv2
from pathlib import Path
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=Path('restore/daynight-review');D=json.load(open(R/'original-corridor-sixth-forward-tracks-private.json'));C=json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);W=np.array([q['world']for q in D],np.float64);cv2.setNumThreads(1);sift=cv2.SIFT_create(nfeatures=6500,contrastThreshold=.015,edgeThreshold=12);clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8));bf=cv2.BFMatcher(cv2.NORM_L2)
source=[]
for q in C:
 row=q['row'];im=cv2.imread(str(R/f'original-corridor-sixth-forward-{row}-train-source-private.jpg'),cv2.IMREAD_GRAYSCALE);im=clahe.apply(im);kp,desc=sift.detectAndCompute(im,None);obs=[];ids=[]
 for i,d in enumerate(D):
  for ob in d['obs']:
   if ob['row']==row:obs.append(ob['pixel']);ids.append(i)
 if not obs or desc is None:continue
 key=np.asarray([k.pt for k in kp]);dist,ix=cKDTree(obs).query(key);source.append((row,kp,desc,np.where(dist<3.2,np.asarray(ids)[ix],-1)))
results=[]
for name in ('IMG_4253','IMG_4259'):
 im=cv2.imread(str(S/(name+'-1800-private.jpg')),cv2.IMREAD_GRAYSCALE);assert im is not None;h,w=im.shape;day=clahe.apply(im);kp,des=sift.detectAndCompute(day,None);assert des is not None;matches={}
 for row,k,ds,ids in source:
  # Match only known feature-track observations, never use arbitrary source
  # image features to fit geometry. Cross-day descriptor ratio and consensus.
  use=np.flatnonzero(ids>=0)
  if len(use)<4:continue
  pair=bf.knnMatch(ds[use],des,k=2)
  for x,y in pair:
   if x.distance>.76*y.distance:continue
   tid=int(ids[use[x.queryIdx]]);pt=np.asarray(kp[x.trainIdx].pt);matches.setdefault(tid,[]).append((pt,float(x.distance/y.distance),row))
 chosen=[]
 for tid,a in matches.items():
  b=min(a,key=lambda x:x[1]);same=[q for q in a if np.linalg.norm(q[0]-b[0])<8]
  if len(same)>=2 or b[1]<.59:chosen.append((tid,np.median([q[0]for q in same],axis=0),len(same)))
 print(name,'rawTrackCandidates',len(matches),'qualified',len(chosen),flush=True)
 if len(chosen)<10:results.append(dict(name=name,rawTrackCandidates=len(matches),qualified=len(chosen),selected=False,reason='Insufficient independent cross-day feature correspondence'));continue
 obj=np.asarray([W[a[0]]for a in chosen]);pix=np.asarray([a[1]for a in chosen]);rng=np.random.default_rng(1263);order=rng.permutation(len(chosen));n=max(3,len(order)//4);reserve=order[:n];fit=order[n:];best=None
 for ratio in np.linspace(.92,1.08,9):
  f=w*24./36*ratio;K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
  ok,rv,tv,inl=cv2.solvePnPRansac(obj[fit],pix[fit],K,None,iterationsCount=2500,reprojectionError=5.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
  if not ok or inl is None or len(inl)<6:continue
  inl=fit[inl.ravel()];rv,tv=cv2.solvePnPRefineLM(obj[inl],pix[inl],K,None,rv,tv);a=cv2.projectPoints(obj,rv,tv,K,None)[0].reshape(-1,2);err=np.linalg.norm(a-pix,axis=1);score=(len(inl),-float(np.median(err[inl])));rot=cv2.Rodrigues(rv)[0];cam=(-rot.T@tv).ravel();rec=dict(focalPx=float(f),fitInliers=len(inl),fitMedianPx=float(np.median(err[inl])),reserveCount=len(reserve),reserveMedianPx=float(np.median(err[reserve])),reserveWithin6px=int((err[reserve]<6).sum()),worldCamera=cam.tolist(),worldToCamera=rot.tolist(),translation=tv.ravel().tolist(),resolution=[w,h]);
  if best is None or score>best[0]:best=(score,rec)
 if best:
  rec=best[1];rec.update(name=name,qualified=len(chosen),selected=bool(rec['fitInliers']>=7 and rec['reserveWithin6px']>=3 and rec['reserveMedianPx']<6),limits='Cross-day source training camera approximate registration; reserved feature tracks excluded from fitting. Do not select unreliable or insufficiently supported calibration.');results.append(rec);print({k:v for k,v in rec.items()if k not in ('worldCamera','worldToCamera','translation')},flush=True)
 else:results.append(dict(name=name,qualified=len(chosen),selected=False,reason='No stable source-derived camera pose'))
(R/'original-corridor-day-reference-calibration-trial-private.json').write_text(json.dumps(results,indent=2))
