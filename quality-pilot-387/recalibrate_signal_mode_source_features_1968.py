"""Recalibrate existing day/night source photos against fixed 3D skyline
feature tracks from authorized dusk panorama training alone. Actual source
RGB matches only; no whole-photo reserves used. Hold out track IDs before
robust PnP; accept only enough independent correspondences and validation gain."""
import cv2,numpy as np,json
from pathlib import Path
cv2.setNumThreads(5)
O=Path('journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-source-calibration-private.json'));D=np.load(O/'east-fused-tracks-private.npz')['world'];obs=json.load(open(O/'east-fused-observations-private.json'))['observations'];rng=np.random.default_rng(1968)
# Recreate exact SIFT descriptor index used when tracks were originally built.
sift=cv2.SIFT_create(nfeatures=9000,contrastThreshold=.013,edgeThreshold=15);bf=cv2.BFMatcher(cv2.NORM_L2)
desc={}
for i in [44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88]:
 im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros_like(g);mask[100:int(1400*.78+12),75:-75]=255
 k,d=sift.detectAndCompute(g,mask);pairs=[(j,p[1])for j,v in enumerate(obs)for p in v if p[0]==i]
 desc[i]=(np.array([p[0]for p in pairs],int),d[np.array([p[1]for p in pairs],int)])
report=[];results={}
for mode in ['day','night']:
 for cam in cams[mode]:
  if cam['gold']['inImageFraction']==0 and cam['green-high']['inImageFraction']==0:continue
  name=cam['group'].split()[-1];im=cv2.imread(str(O/f'mode-{mode}-sources-private'/cam['sourceColor']),cv2.IMREAD_UNCHANGED);h,w=im.shape[:2];g=cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2GRAY)
  # Restrict to broadly plausible skyline image region, not old depth mask (it misregisters new geometry).
  mask=np.zeros((h,w),np.uint8);mask[:int(.8*h)]=255
  if mode=='night':mask[g<18]=0
  k,d=sift.detectAndCompute(g,mask);xy=np.array([p.pt for p in k])
  if d is None or len(d)<20:continue
  candidates={}
  for i,(ids,ds) in desc.items():
   if len(ds)<10:continue
   matches=bf.knnMatch(ds,d,k=2)
   for m,n in matches:
    if m.distance>.76*n.distance:continue
    j=ids[m.queryIdx];score=m.distance/n.distance
    # same 3D track may match repeatedly; retain best descriptor similarity.
    if j not in candidates or score<candidates[j][0]:candidates[j]=(score,m.trainIdx)
  # Enforce distinct target keypoints; stronger match wins.
  found=[];seen=set()
  for j,(score,kp)in sorted(candidates.items(),key=lambda x:x[1][0]):
   if kp in seen:continue
   found.append((j,kp,score));seen.add(kp)
  if len(found)<10:
   report.append({'mode':mode,'source':name,'candidateMatches':len(found),'accepted':False,'reason':'insufficient descriptor matches'});continue
  inds=np.array([v[0]for v in found]);P=D[inds].astype(np.float64);uv=xy[np.array([v[1]for v in found])].astype(np.float64)
  fx,fy=cam['focalNormalized'];K=np.array([[w*fx,0,w/2-.5],[0,h*fy,h/2-.5],[0,0,1.]],np.float64)
  origin=np.array(cam['originBlender'])[[0,2,1]];origin[2]*=-1;A=np.array(cam['axesBlender'])[:,[0,2,1]];A[:,2]*=-1
  rv=cv2.Rodrigues(A)[0];tv=-A@origin
  # Stable out-of-fit track split from numeric index; never select by candidate repr error.
  train=(inds%5)!=0;test=~train
  if train.sum()<8 or test.sum()<3:continue
  old=cv2.projectPoints(P,rv,tv,K,None)[0].reshape(-1,2);eb=np.linalg.norm(old-uv,axis=1)
  # PnP RANSAC handles wrong repeated-window matches and incorrect historic camera pose.
  ok,rv2,tv2,inlier=cv2.solvePnPRansac(P[train],uv[train],K,None,iterationsCount=6000,reprojectionError=7.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
  if not ok or inlier is None or len(inlier)<8:
   report.append({'mode':mode,'source':name,'candidateMatches':len(P),'accepted':False,'reason':'PnP insufficient consistent inliers'});continue
  j= inlier[:,0];rv2,tv2=cv2.solvePnPRefineLM(P[train][j],uv[train][j],K,None,rv2,tv2)
  pred=cv2.projectPoints(P,rv2,tv2,K,None)[0].reshape(-1,2);ea=np.linalg.norm(pred-uv,axis=1);A2=cv2.Rodrigues(rv2)[0];C2=-A2.T@tv2.ravel()
  # Candidate matches include outliers; report all test errors and test inlier counts,
  # with no filtering based only on the candidate improvement.
  accepted=(len(j)>=12 and np.median(ea[test])<np.median(eb[test])*.8 and (ea[test]<10).sum()>=3 and np.linalg.norm(C2-origin)<1100 and -35<C2[1]<80)
  # Keep camera-height plausibility explicit; long-range PnP can recover biased positions.
  q={'mode':mode,'source':name,'candidateMatches':len(P),'fitMatches':int(train.sum()),'fitInliers':len(j),'validationMatches':int(test.sum()),'validationBeforeMedianPixels':float(np.median(eb[test])),'validationAfterMedianPixels':float(np.median(ea[test])),'validationBeforeUnder10px':int((eb[test]<10).sum()),'validationAfterUnder10px':int((ea[test]<10).sum()),'oldCameraMap':origin.tolist(),'candidateCameraMap':C2.tolist(),'accepted':bool(accepted)}
  report.append(q);print(q,flush=True)
  if accepted:
   results[name]={'mode':mode,'sourceColor':cam['sourceColor'],'sourceDepth':cam['sourceDepth'],'originMap':C2.tolist(),'frameMap':A2.tolist(),'K':K.tolist(),'oldCameraMap':origin.tolist(),'fitInlierCount':len(j)}
(O/'east-mode-recalibration-public.json').write_text(json.dumps({'limits':'Descriptor-only source photo matching to dusk 3D training tracks, fixed focal/principal prior and robust PnP. Track IDs mod5 reserved before fitting; matches include outliers. Mode source photos are prior training sources, not independent final camera reserves.','results':report},indent=2))
(O/'east-mode-recalibrated-cameras-private.json').write_text(json.dumps(results,indent=2))
