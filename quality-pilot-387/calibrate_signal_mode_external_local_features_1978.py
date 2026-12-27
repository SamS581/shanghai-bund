"""Diagnostic mode camera calibration from non-target architectural tracks.
Shanghai Tower and SWFC tracks are explicitly excluded. Target facade colors
remain reserved. Existing whole-photo comparison is retained; this is a
pose-conditioned test, not a claim of an untouched full camera benchmark."""
import numpy as np,cv2,json
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958');J=O.parent;cv2.setNumThreads(2)
D=np.load(O/'east-fused-tracks-private.npz')['world'];obs=json.load(open(O/'east-fused-observations-private.json'))['observations']
# Fixed independently fitted physical geometry centers, excluded from pose.
xz=D[:,[0,2]]
external=(np.linalg.norm(xz-[1441.44,470.43],axis=1)>105)&(np.linalg.norm(xz-[1684.72,347.81],axis=1)>115)&(D[:,1]>24)
sift=cv2.SIFT_create(nfeatures=9000,contrastThreshold=.013,edgeThreshold=15);bf=cv2.BFMatcher(cv2.NORM_L2);desc={};rng=np.random.default_rng(1978)
for i in [44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88]:
 im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros_like(g);mask[100:int(1400*.78+12),75:-75]=255;k,d=sift.detectAndCompute(g,mask)
 pairs=[(j,p[1])for j,v in enumerate(obs) if external[j] for p in v if p[0]==i]
 if pairs:desc[i]=(np.array([p[0]for p in pairs],int),d[np.array([p[1]for p in pairs],int)])
out={};report=[]
for mode,names in [('day',['day-north-color']),('night',['owner-night-01','owner-night-03'])]:
 folder=J/('signal-native-day-1696' if mode=='day' else 'signal-native-night-1695');rows=json.load(open(folder/('day-source-camera-private.json'if mode=='day'else'night-source-camera-private.json')))['rows']
 for name in names:
  q=next(r for r in rows if r['name']==name);raw=cv2.imread(str(folder/f'{name}-source-private.png'),-1);g=cv2.cvtColor(raw[:,:,:3],cv2.COLOR_BGR2GRAY);mask=np.zeros_like(g);mask[raw[:,:,3]>150]=255
  # Local descriptor search uses two magnifications and source RGB behind
  # old geometry-derived alpha. Exclude targeted tower world tracks.
  allxy=[];alld=[]
  for scale in [1.,1.6]:
   gg=cv2.resize(g,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale>1 else g
   mm=cv2.resize(mask,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST) if scale>1 else mask
   mm=cv2.dilate(mm,np.ones((19,19),np.uint8))
   kk,dd=sift.detectAndCompute(gg,mm)
   if dd is not None:allxy.append(np.array([v.pt for v in kk])/scale);alld.append(dd)
  if not alld:continue
  xy=np.concatenate(allxy);d=np.concatenate(alld)
  kd=cKDTree(xy);A=np.array([q[n]for n in ['rightBlender','downBlender','forwardBlender']])[:,[0,2,1]];A[:,2]*=-1;C=np.array(q['centerBlender'])[[0,2,1]];C[2]*=-1
  f=np.array([q['fx'],q['fy']]);c=np.array([q['cx'],q['cy']]);cam=(D-C)@A.T;pred=cam[:,:2]/cam[:,2,None]*f+c
  cand={}
  for i,(trackids,ds) in desc.items():
   for j,dd in zip(trackids,ds):
    if cam[j,2]<80:continue
    radius=max(32,0.035*q['W']);near=kd.query_ball_point(pred[j],radius)
    if len(near)<2:continue
    dist=np.linalg.norm(d[near]-dd,axis=1);order=np.argsort(dist)
    # Local spatial matches are still descriptor-qualified. Duplicate
    # magnification detections within 3px aren't distinct alternatives.
    k0=near[order[0]];alts=[z for z in order[1:] if np.linalg.norm(xy[near[z]]-xy[k0])>3]
    if not alts:continue
    score=dist[order[0]]/max(dist[alts[0]],1e-8)
    if score>.89 or dist[order[0]]>320:continue
    if j not in cand or score<cand[j][0]:cand[j]=(score,k0)
  found=[];used=set()
  for j,(_,m) in sorted(cand.items(),key=lambda x:x[1][0]):
   if m in used:continue
   found.append((j,m));used.add(m)
  ids=np.array([j for j,_ in found],np.int32);target=xy[np.array([m for _,m in found],np.int32)];P=D[ids]
  train=ids%5!=0;test=~train;zero=np.zeros(4)
  def project(p,xyz=P):
   M=Rotation.from_rotvec(p[:3]).as_matrix()@A;co=(xyz-C)@M.T
   return co[:,:2]/co[:,2,None]*f*np.exp(p[3])+c
  def error(p):return np.linalg.norm(project(p)-target,axis=1)
  old=error(zero)
  if train.sum()<8 or test.sum()<3:report.append({'mode':mode,'source':name,'matches':len(ids),'accepted':False,'reason':'too few external feature candidates'});continue
  ind=np.flatnonzero(train);best=None
  bounds=([-0.14]*3+[-.28],[.14]*3+[.28])
  for k in range(100):
   ii=rng.choice(ind, min(6,len(ind)),False)
   f0=least_squares(lambda x:(project(x,P[ii])-target[ii]).ravel(),zero,bounds=bounds,max_nfev=40,loss='soft_l1',f_scale=4)
   ee=error(f0.x);ok=train&(ee<6)
   score=(int(ok.sum()),-float(np.median(ee[train])))
   if best is None or score>best[0]:best=(score,f0.x,ok)
  if best[0][0]<8:report.append({'mode':mode,'source':name,'matches':len(ids),'inliers':best[0][0],'accepted':False,'reason':'too few robust external matches'});continue
  ii=np.flatnonzero(best[2]);x=least_squares(lambda x:(project(x,P[ii])-target[ii]).ravel(),best[1],bounds=bounds,max_nfev=100,loss='soft_l1',f_scale=3).x
  e=error(x);MT=Rotation.from_rotvec(x[:3]).as_matrix()@A;FF=f*np.exp(x[3]);ok=(np.median(e[test])<np.median(old[test])*.80 and (e[test]<8).sum()>=3 and (e[test]<8).sum()>(old[test]<8).sum())
  r={'source':name,'mode':mode,'matches':len(ids),'fitInliers':len(ii),'reservedTrackCount':int(test.sum()),'reservedTrackPriorMedian':float(np.median(old[test])),'reservedTrackCandidateMedian':float(np.median(e[test])),'reservedTrackPriorUnder8':int((old[test]<8).sum()),'reservedTrackCandidateUnder8':int((e[test]<8).sum()),'focalScale':float(np.exp(x[3])),'accepted':bool(ok)}
  report.append(r);print(r,flush=True)
  if ok:
   B=MT[:,[0,2,1]];B[:,1]*=-1;q2=dict(q);q2.update({'rightBlender':B[0].tolist(),'downBlender':B[1].tolist(),'forwardBlender':B[2].tolist(),'fx':float(FF[0]),'fy':float(FF[1])});out[name]=q2
(O/'east-external-architecture-mode-local-cameras-private.json').write_text(json.dumps(out,indent=2));(O/'east-external-architecture-mode-local-calibration-public.json').write_text(json.dumps({'limits':'Non-target external dusk feature tracks only, target centers excluded. Fixed camera center, fit rotation and shared focal factor, robust held-out external track split. Diagnostics of source pose, not independent target texture training.','rows':report},indent=2));print(report,flush=True)
