"""Independent static-feature validation and training-only 3-view triangulation.
API cluster pose convention ENU (x east, y north, z up), perspective camera
normalized focal and radial distortion. Road captures are not lateral promenade views.
"""
import argparse,json,zlib,hashlib
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True)
cv2.setNumThreads(2)
def ecef(lon,lat,h=0):
 lon,lat=np.radians([lon,lat]);N=6378137./np.sqrt(1-.00669437999014*np.sin(lat)**2);return np.array([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-.00669437999014)+h)*np.sin(lat)])
def enu(lon,lat):
 lon,lat=np.radians([lon,lat]);s,c=np.sin(lon),np.cos(lon);t,u=np.sin(lat),np.cos(lat);return np.array([[-s,c,0],[-t*c,-t*s,u],[u*c,u*s,t]])
E=enu(121.48613,31.2397);O=ecef(121.48613,31.2397);cl=json.loads(zlib.decompress((a.root/'road.cluster').read_bytes()))[0];ref=cl['reference_lla'];off=E@(ecef(ref['longitude'],ref['latitude'],ref['altitude'])-O);frame=E@enu(ref['longitude'],ref['latitude']).T
rows=sorted([json.loads(f.read_text()) for f in a.root.glob('[0-9]*.json')],key=lambda q:q['captured_at']);shots=list(cl['shots'].values());cs=[];poses=[];features={}
sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.012);bf=cv2.BFMatcher()
for i,r in enumerate(rows):
 id=r['id'];q=min(shots,key=lambda q:abs(q['capture_time']-r['captured_at']/1000));assert abs(q['capture_time']-r['captured_at']/1000)<.12
 R=Rotation.from_rotvec(q['rotation']).as_matrix();C=frame@(-R.T@np.array(q['translation']))+off;Rw=R@frame.T;cs.append(C);poses.append((C,Rw))
 im=cv2.imread(str(a.root/(id+'.jpg')),cv2.IMREAD_REDUCED_COLOR_2);assert im.shape[:2]==(1512,2016)
 h,w=im.shape[:2];f,k1,k2=r['camera_parameters'];K=np.array([[f*w,0,(w-1)/2],[0,f*w,(h-1)/2],[0,0,1.]])
 mask=np.zeros((h,w),np.uint8);mask[80:650,1250:]=255
 kp,de=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);uv=np.array([k.pt for k in kp],np.float32);und=cv2.undistortPoints(uv[:,None,:],K,np.array([k1,k2,0,0,0.])).reshape(-1,2);ray=np.c_[und,np.ones(len(und))]@Rw;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
 col=im[np.clip(np.rint(uv[:,1]).astype(int),0,h-1),np.clip(np.rint(uv[:,0]).astype(int),0,w-1),::-1];features[i]=(uv,de,ray,col,K,np.array([k1,k2,0,0,0.]))
 print(i,id,len(uv),flush=True)
cs=np.array(cs);hold=set(range(4,len(rows),5));train=[i for i in range(len(rows)) if i not in hold]
def mutual(i,j):
 da,db=features[i][1],features[j][1];x={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(da,db,k=2) if m.distance<.74*n.distance};y={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(db,da,k=2) if m.distance<.74*n.distance};return {k:v for k,v in x.items() if y.get(v)==k}
def triangulate(ids,ix):
 C=cs[ids];ray=np.stack([features[i][2][j] for i,j in zip(ids,ix)],1);M=np.eye(3)-ray[...,None]*ray[...,None,:];A=M.sum(1);b=np.einsum('tijk,ik->tj',M,C);ok=np.linalg.cond(A)<1e7;X=np.zeros((len(ix[0]),3));X[ok]=np.linalg.solve(A[ok],b[ok,...,None])[...,0]
 dep=[];err=[]
 for i,j in zip(ids,ix):
  c,R=poses[i];cam=(X-c)@R.T;dep.append(cam[:,2]);p0=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),features[i][4],features[i][5])[0].reshape(-1,2);err.append(np.linalg.norm(p0-features[i][0][j],axis=1))
 return X,np.max(err,axis=0),ok&(np.min(dep,axis=0)>2)&(np.max(dep,axis=0)<250)
tracks=[];point=[];color=[];pairStats=[]
for k in range(len(train)-2):
 i,j,l=train[k:k+3]
 if min(np.linalg.norm(cs[i]-cs[j]),np.linalg.norm(cs[j]-cs[l]))<2.5:continue
 x=mutual(i,j);y=mutual(j,l);pairs=[(u,v,y[v]) for u,v in x.items() if v in y]
 if len(pairs)<3:continue
 u,v,w=np.array(pairs).T;X,e,good=triangulate([i,j,l],[u,v,w]);ok=good&(e<2.5);point.append(X[ok]);color.append(features[j][3][v[ok]]);tracks.append({'ids':[rows[t]['id'] for t in [i,j,l]],'tracks':len(pairs),'accepted':int(ok.sum()),'medianPx':float(np.median(e[ok])) if ok.any() else None})
 print('triplet',i,j,l,int(ok.sum()),flush=True)
for j in sorted(hold):
 i=max(t for t in train if t<j);l=min([t for t in train if t>j],default=i)
 if i==l:continue
 x=mutual(i,j);y=mutual(j,l);pairs=[(u,v,y[v]) for u,v in x.items() if v in y]
 if len(pairs)<3:continue
 u,v,w=np.array(pairs).T;X,e,good=triangulate([i,l],[u,w]);c,R=poses[j];cam=(X-c)@R.T;pr=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),features[j][4],features[j][5])[0].reshape(-1,2);err=np.linalg.norm(pr-features[j][0][v],axis=1);ok=good&(e<2.5)&(cam[:,2]>2)
 pairStats.append({'id':rows[j]['id'],'twoTrainSupport':int(ok.sum()),'heldoutMedianPixel':float(np.median(err[ok])) if ok.any() else None,'under3px':int(np.sum(ok&(err<3)))})
X=np.concatenate(point);rgb=np.concatenate(color);# convert ENU to existing world x/east,y/up,z/south
xyz=X[:,[0,2,1]]*np.array([1,1,-1]);np.savez_compressed(a.out/'road-static-tracks.npz',xyz=xyz,rgb=rgb)
report={'source':'Mapillary same-day road perspective sequence BFekPZSqLA0GmTNhfnj782, deleted_user, CC BY-SA 4.0. Provider raw cluster not redistributed.','photos':len(rows),'train':len(train),'holdouts':[rows[i]['id'] for i in sorted(hold)],'clusterShots':len(shots),'clusterPoints':len(cl['points']),'trainingThreeViewPoints':len(xyz),'trainTriplets':tracks,'holdoutValidation':pairStats,'limits':'Static right/upper architectural ROI, not yet cross-aligned to pedestrian survey; possible windscreen reflections and moving objects. No holdout used for point construction. Relatively positioned provider poses, altitude datum not surveyed.'}
(a.out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',len(xyz),len(pairStats),flush=True)
