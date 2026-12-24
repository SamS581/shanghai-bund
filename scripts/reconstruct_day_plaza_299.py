"""Recover real lateral daytime plaza geometry from calibrated public views.
Only the 17 frozen training photographs establish points/plane, 4 whole
photographs reserved for independent reprojection. Altitude/scale need
cross-registration to the dusk pavement before integration.
"""
import json,argparse
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
m=json.load(open(a.dataset/'manifest.json'));rows=[v for v in m['views'] if v['provenance']=='public'];C=np.array([v['cameraWorldM'] for v in rows]);R=np.array([Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix() for v in rows]);K=np.array([v['K'] for v in rows]);train=[i for i,v in enumerate(rows) if v['role']=='train'];hold=[i for i,v in enumerate(rows) if v['role']=='holdout'];sift=cv2.SIFT_create(nfeatures=7500,contrastThreshold=.006);bf=cv2.BFMatcher();features=[]
for i,v in enumerate(rows):
 img=cv2.imread(str(a.dataset/v['role']/'images'/v['name']));h,w=img.shape[:2];mask=np.zeros((h,w),np.uint8);mask[int(.61*h):int(.96*h),int(w*.06):int(w*.94)]=255;kp,d=sift.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),mask);uv=np.array([q.pt for q in kp]);ray=np.c_[(uv[:,0]-K[i,0,2])/K[i,0,0],(uv[:,1]-K[i,1,2])/K[i,1,1],np.ones(len(uv))]@R[i];ray/=np.linalg.norm(ray,axis=1,keepdims=True);features.append((uv,d,ray,img));print(i,v['role'],len(uv),flush=True)
def matches(i,j):
 d,e=features[i][1],features[j][1];a={v.queryIdx:v.trainIdx for v,n in bf.knnMatch(d,e,k=2) if v.distance<.77*n.distance};b={v.queryIdx:v.trainIdx for v,n in bf.knnMatch(e,d,k=2) if v.distance<.77*n.distance};return {u:v for u,v in a.items() if b.get(v)==u}
cache={}
def match(i,j):
 if (i,j) not in cache:cache[i,j]=matches(i,j)
 return cache[i,j]
def project(i,X):
 pc=(X-C[i])@R[i].T;z=pc[:,2];return np.c_[pc[:,0]/np.maximum(z,.001)*K[i,0,0]+K[i,0,2],pc[:,1]/np.maximum(z,.001)*K[i,1,1]+K[i,1,2]],z
def triangulate(ids,ix):
 ray=np.stack([features[i][2][j] for i,j in zip(ids,ix)],1);M=np.eye(3)-ray[...,None]*ray[...,None,:];A=M.sum(1);B=np.einsum('tijk,ik->tj',M,C[ids]);ok=np.linalg.cond(A)<1e6;X=np.zeros((len(ix[0]),3));X[ok]=np.linalg.solve(A[ok],B[ok,...,None])[...,0];errs=[]
 for i,j in zip(ids,ix):
  p,z=project(i,X);ok&=(z>.3)&(z<30);errs.append(np.linalg.norm(p-features[i][0][j],axis=1))
 return X,ok,np.max(errs,axis=0)
points=[];records=[];tracks=[];colors=[]
for i in train:
 dst=[j for j in train if i<j and .30<np.linalg.norm(C[i]-C[j])<9]
 for j in dst[:6]:
  d=match(i,j)
  if len(d)<10:continue
  support=[k for k in train if j<k and .3<np.linalg.norm(C[j]-C[k])<7][:3]
  for k in support:
   e=match(j,k);q=[(u,v,e[v]) for u,v in d.items() if v in e]
   if len(q)<6:continue
   ix=np.array(q).T;X,ok,err=triangulate([i,j,k],ix);valid=ok&(err<2.5)&(X[:,1]<min(C[[i,j,k],1])-.15)
   if valid.any():
    points.append(X[valid]);uv=features[j][0][ix[1][valid]];rgb=features[j][3][np.rint(uv[:,1]).astype(int),np.rint(uv[:,0]).astype(int),::-1];colors.append(rgb);tracks.append({'indices':[i,j,k],'count':int(valid.sum()),'medianPx':float(np.median(err[valid]))})
 print('train index',i,'points',sum(map(len,points)),flush=True)
P=np.concatenate(points);rgb=np.concatenate(colors)
# RANSAC on upward-facing plane. Repeated tracks only count once after 5cm voxel dedup.
_,ix=np.unique(np.round(P/.05).astype(np.int32),axis=0,return_index=True);Q=P[ix];rng=np.random.default_rng(299);best=None
for _ in range(1500):
 q=Q[rng.choice(len(Q),3,replace=False)];A=q[:,[0,2,1]].copy();A[:,2]=1
 if np.linalg.cond(A)>1e5:continue
 k=np.linalg.solve(A,q[:,1]);
 if np.linalg.norm(k[:2])>.22:continue
 d=abs(Q[:,1]-Q[:,0]*k[0]-Q[:,2]*k[1]-k[2]);s=(d<.09).sum()
 if best is None or s>best[0]:best=(s,k)
s,k=best;keep=abs(Q[:,1]-Q[:,0]*k[0]-Q[:,2]*k[1]-k[2])<.09;A=np.c_[Q[keep,0],Q[keep,2],np.ones(keep.sum())];k=np.linalg.lstsq(A,Q[keep,1],rcond=None)[0];d=abs(P[:,1]-P[:,0]*k[0]-P[:,2]*k[1]-k[2]);P0=P[d<.09];rgb0=rgb[d<.09]
for j in hold:
 pairs=sorted([i for i in train if np.linalg.norm(C[i]-C[j])<8],key=lambda i:abs(i-j))[:5];errs=[];cnt=0
 for i in pairs:
  for l in pairs:
   if not i<l or np.linalg.norm(C[i]-C[l])<.3:continue
   d=match(i,l);u=match(i,j);tr=[(x,y,u[x]) for x,y in d.items() if x in u]
   if len(tr)<5:continue
   ix=np.array(tr).T;X,ok,err=triangulate([i,l],ix[:2]);good=ok&(err<2.5)&(abs(X[:,1]-X[:,0]*k[0]-X[:,2]*k[1]-k[2])<.09);p,z=project(j,X);e=np.linalg.norm(p-features[j][0][ix[2]],axis=1);errs+=e[good&(z>.3)].tolist()
 records.append({'id':rows[j]['photoId'],'eligible':len(errs),'medianPx':float(np.median(errs)) if errs else None,'under3px':int(np.sum(np.array(errs)<3))})
np.savez_compressed(a.out/'day-ground-tracks.npz',xyz=P0,rgb=rgb0)
report={'source':'filipb / Mapillary CC BY-SA4.0 April 2025 day plaza, existing calibrated perspective images','train':len(train),'holdout':len(hold),'threeViewSamples':len(P),'distinct5cmSamples':len(Q),'planeInlierVoxels':int(keep.sum()),'planeYXZ':k.tolist(),'medianPlaneResidualM':float(np.median(abs(P0[:,1]-P0[:,0]*k[0]-P0[:,2]*k[1]-k[2]))),'cameraHeightAbovePlaneM':np.round(C[:,1]-C[:,0]*k[0]-C[:,2]*k[1]-k[2],3).tolist(),'trainTriplets':tracks,'holdoutValidation':records,'limits':'Ground ROI contains some moving people; multiview and planar RANSAC rejects inconsistent geometry. Pose orientations previously used static scene references; holdout photo colors excluded from fit. Cross-time absolute plane alignment not yet established.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='trainTriplets'},flush=True)
