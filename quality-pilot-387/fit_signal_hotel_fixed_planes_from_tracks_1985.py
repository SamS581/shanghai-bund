"""Measure local fixed hotel facade plane residuals from independently
matched training-image window features. SIFT on rectified original
panoramas supplies feature correspondences; two-view closest-ray
triangulation checks source support. Entire reserved photos excluded."""
from pathlib import Path
import json,cv2,numpy as np
from scipy.optimize import least_squares
cv2.setNumThreads(2)
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.012,edgeThreshold=12);bf=cv2.BFMatcher(cv2.NORM_L2);report={}
for f in sorted(O.glob('hotel-wall-*-visibility-private.npz')):
 key=f.name.split('hotel-wall-')[1].split('-visibility')[0];q=np.load(f);v=q['vertices'];U=v[1]-v[0];V=v[3]-v[0];N=q['normal'];W,H=q['targetSize'];xx,yy=np.meshgrid((np.arange(W)+.5)/W,1-(np.arange(H)+.5)/H);P=v[0]+xx[...,None]*U+yy[...,None]*V;features=[]
 for j,i in enumerate(q['train']):
  im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[int(i)]['id']}.jpg"));d=P-C[i];d/=np.linalg.norm(d,axis=2)[...,None];loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));u=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);z=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);rgb=cv2.remap(im,u,z,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);mask=cv2.resize(q['masks'][j],(W,H),interpolation=cv2.INTER_NEAREST)*255;mask=cv2.erode(mask,np.ones((9,9),np.uint8))
  kp,des=sift.detectAndCompute(gray,mask);xy=np.array([k.pt for k in kp]);features.append((int(i),xy,des));print('FEATURES',key,i,len(xy))
 tracks=[]
 for ii,(i,x0,d0) in enumerate(features):
  if d0 is None or len(d0)<10:continue
  for j,x1,d1 in features[ii+1:]:
   if d1 is None or len(d1)<10 or np.linalg.norm(C[i]-C[j])<6:continue
   m=bf.knnMatch(d0,d1,k=2);back=bf.knnMatch(d1,d0,k=2);rev={a.queryIdx:a.trainIdx for a,b in back if a.distance<.78*b.distance}
   for a,b in m:
    if a.distance>=.78*b.distance or rev.get(a.trainIdx)!=a.queryIdx:continue
    p0,p1=x0[a.queryIdx],x1[a.trainIdx]
    if np.linalg.norm(p0-p1)>45:continue
    def point(p):return v[0]+(p[0]+.5)/W*U+(1-(p[1]+.5)/H)*V
    P0,P1=point(p0),point(p1);r0=P0-C[i];r0/=np.linalg.norm(r0);r1=P1-C[j];r1/=np.linalg.norm(r1)
    if np.dot(r0,r1)>np.cos(np.deg2rad(2.8)):continue
    M=np.column_stack([r0,-r1]);t=np.linalg.lstsq(M,C[j]-C[i],rcond=None)[0]
    if np.min(t)<=0:continue
    B0=C[i]+r0*t[0];B1=C[j]+r1*t[1];gap=np.linalg.norm(B0-B1);X=(B0+B1)*.5;off=(X-v[0])@N
    if gap>.6 or abs(off)>6:continue
    u=(X-v[0])@U/(U@U);vv=(X-v[0])@V/(V@V)
    if -.04<u<1.04 and -.04<vv<1.04:tracks.append([u,vv,off,gap,i,j])
 print('TRACKS',key,len(tracks))
 T=np.array(tracks)
 if len(T)<25:report[key]={'triangulatedMatches':len(T),'fitAccepted':False};continue
 # Weight unique patch positions by robust per-cell median to avoid
 # oversampling repeated grid windows. Predesignated deterministic holdout.
 cells=np.floor(T[:,:2]*[16,16]).astype(int);Y=[]
 for k in np.unique(cells,axis=0):
  a=T[np.all(cells==k,axis=1)];Y.append(np.median(a,axis=0))
 Y=np.array(Y);rng=np.random.default_rng(955+len(T));perm=rng.permutation(len(Y));held=perm[::4];train=np.setdiff1d(perm,held)
 if len(train)<15 or len(held)<5:report[key]={'triangulatedMatches':len(T),'cells':len(Y),'fitAccepted':False};continue
 B=np.c_[np.ones(len(Y)),(Y[:,0]-.5)*np.linalg.norm(U),(Y[:,1]-.5)*np.linalg.norm(V)]
 z=Y[:,2];fit=least_squares(lambda a:B[train]@a-z[train],[np.median(z[train]),0,0],loss='soft_l1',f_scale=.35).x
 old=float(np.median(abs(z[held])));new=float(np.median(abs(B[held]@fit-z[held])))
 corners=np.array([[1,-np.linalg.norm(U)/2,-np.linalg.norm(V)/2],[1,np.linalg.norm(U)/2,-np.linalg.norm(V)/2],[1,np.linalg.norm(U)/2,np.linalg.norm(V)/2],[1,-np.linalg.norm(U)/2,np.linalg.norm(V)/2]])@fit
 accepted=bool(new<old*.8 and max(abs(corners))<2.5 and new<.75)
 report[key]={'triangulatedMatches':len(T),'spatialUniqueCells':len(Y),'heldoutCells':len(held),'medianRayGapM':float(np.median(T[:,3])),'previousMedianPlaneResidualM':old,'proposedMedianPlaneResidualM':new,'planeCornerOffsetsM':corners.tolist(),'fitAccepted':accepted}
 # Native feature observations and absolute model vertices stay private.
 np.savez_compressed(O/f'hotel-wall-{key}-plane-tracks-private.npz',tracks=T,cellMedians=Y,train=train,hold=held,fit=fit,vertices=v,normal=N)
 print('FIT',key,report[key])
(O/'hotel-wall-plane-track-fit-public.json').write_text(json.dumps({'limits':'Pairwise triangulation of rectified training features, reserved whole photographs excluded. Held-out spatial cells, not independent complete cameras; only bounded robust fit accepted. Repetitive windows can produce ambiguities.','faces':report},indent=2))
