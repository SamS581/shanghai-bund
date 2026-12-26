"""Lower plaza sparse multiview ground feature tracks.
No appearance reserve photos or drawing-grid pixels used. Require mutual
SIFT, ray/epipolar consistency, >=3 source cameras, LOO reprojection.
Source-derived coordinates not a surveyed route."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import cv2,numpy as np,json,time
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'signal-lower-features-1603';D.mkdir(exist_ok=True);S=P/'west-full-feature-refine-1559';M=P/'west-full-masks-1564';cam=json.load(open(S/'camera-list-1559-private.json'));a=np.load(S/'west-full-corrected-1559-private.npz');C=a['C'];R=a['R']
files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};ids=list(range(55,76,2));W,H,F=1300,880,610.;T=np.array([166.,-3.,510.]);xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5))
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def basis(i):
 f=unit(T-C[i]);r=unit(np.cross(f,[0,1,0]));return f,r,np.cross(r,f)
def ray(i,uv):
 f,r,u=basis(i);q=np.array(uv);return unit(f+(q[...,0,None]+.5-W/2)/F*r+(H/2-q[...,1,None]-.5)/F*u)
def project(i,Q):
 f,r,u=basis(i);d=Q-C[i];return np.stack([F*(d@r)/(d@f)+W/2-.5,H/2-F*(d@u)/(d@f)-.5],axis=-1)
cv2.setNumThreads(2);sift=cv2.SIFT_create(0,contrastThreshold=.008,edgeThreshold=12);kp={};des={};dirs={};colors={};labs={};sh={}
t0=time.time()
for i in ids:
 f,r,u=basis(i);rr=unit(f+xx[...,None]/F*r+yy[...,None]/F*u);local=rr@R[i];im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2);h,w=im.shape[:2];th=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);el=np.arcsin(local[...,1]);mx=(th/(2*np.pi)*w-.5).astype('f4');my=((.5-el/np.pi)*h-.5).astype('f4');rgb=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lb=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);ms=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0);mh,mw=lb.shape;lx=(th/(2*np.pi)*mw-.5).astype('f4');ly=((.5-el/np.pi)*mh-.5).astype('f4');lb=cv2.remap(lb,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);ms=cv2.remap(ms,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask=((ms>0)&np.isin(lb,[0,1,9])).astype('u1')*255;print('mask',i,int((mask>0).sum()),flush=True);mask=cv2.erode(mask,np.ones((3,3),'u1'));gray=cv2.createCLAHE(clipLimit=2.5,tileGridSize=(12,12)).apply(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY));k,d=sift.detectAndCompute(gray,mask)
 pt=np.array([q.pt for q in k]).reshape(-1,2);kp[i]=pt;des[i]=d;dirs[i]=ray(i,pt);xy=np.clip(np.round(pt).astype('i4'),[0,0],[W-1,H-1]);colors[i]=rgb[xy[:,1],xy[:,0],::-1]/255;labs[i]=lb[xy[:,1],xy[:,0]];print('features',i,len(pt),flush=True)
# pair matching and two-ray closest point with minimum angle.
def pair_points(O1,O2,V1,V2):
 b=np.sum(V1*V2,axis=-1);den=1-b*b;w=O1-O2;d=V1@w;e=V2@w;s=(b*e-d)/np.maximum(den,1e-8);t=(e-b*d)/np.maximum(den,1e-8);p=O1+s[:,None]*V1;q=O2+t[:,None]*V2;return (p+q)*.5,np.linalg.norm(p-q,axis=-1),s,t,b
matcher=cv2.BFMatcher();edges=[]
for ni,i in enumerate(ids):
 for j in ids[ni+1:]:
  d0=np.linalg.norm(C[i]-C[j])
  if not 2.5<d0<25:continue
  if des[i] is None or des[j] is None or len(des[i])<2 or len(des[j])<2:continue
  ab=matcher.knnMatch(des[i],des[j],k=2);ba=matcher.knnMatch(des[j],des[i],k=2);back={p.queryIdx:p.trainIdx for row in ba if len(row)==2 for p,q in [row] if p.distance<.74*q.distance}
  ij=[(p.queryIdx,p.trainIdx,p.distance)for row in ab if len(row)==2 for p,q in [row] if p.distance<.74*q.distance and back.get(p.trainIdx)==p.queryIdx]
  if not ij:continue
  ii,jj,dd=np.array(ij).T;ii=ii.astype(int);jj=jj.astype(int);Q,g,s,t,b=pair_points(C[i],C[j],dirs[i][ii],dirs[j][jj]);err=np.maximum(np.linalg.norm(project(i,Q)-kp[i][ii],axis=-1),np.linalg.norm(project(j,Q)-kp[j][jj],axis=-1))
  ok=(g<.45)&(s>5)&(t>5)&(b<np.cos(np.deg2rad(2)))&(err<2.5)&(Q[:,0]>115)&(Q[:,0]<196)&(Q[:,2]>455)&(Q[:,2]<555)&(Q[:,1]>-7)&(Q[:,1]<-1.8)
  for a,b,c in zip(ii[ok],jj[ok],err[ok]):edges.append((float(c),(i,int(a)),(j,int(b))))
print('qualified pair edges',len(edges),flush=True)
# Merge tracks, disallow two keypoints from one source camera.
parent={};members={}
def root(x):
 if x not in parent:parent[x]=x;members[x]={x[0]:x[1]}
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
for _,x,y in sorted(edges):
 a,b=root(x),root(y)
 if a==b or set(members[a])&set(members[b]):continue
 if len(members[a])<len(members[b]):a,b=b,a
 parent[b]=a;members[a].update(members.pop(b))
def fit(obs):
 i=np.array([q[0]for q in obs]);v=np.array([dirs[j][k]for j,k in obs]);pp=np.eye(3)[None]-v[:,:,None]*v[:,None,:];return np.linalg.solve(pp.sum(0),np.einsum('nij,nj->i',pp,C[i]))
X=[];RGB=[];L=[];counts=[];err=[];loo=[];bas=[]
for mm in members.values():
 if len(mm)<3:continue
 obs=list(mm.items());base=max(np.linalg.norm(C[i]-C[j])for i,_ in obs for j,_ in obs)
 if base<5:continue
 try:Q=fit(obs);e=[float(np.linalg.norm(project(i,Q)-kp[i][k]))for i,k in obs];lo=[float(np.linalg.norm(project(i,fit(obs[:a]+obs[a+1:]))-kp[i][k]))for a,(i,k)in enumerate(obs)]
 except np.linalg.LinAlgError:continue
 if np.median(e)>2. or np.max(e)>4 or np.median(lo)>4. or Q[1]<-7 or Q[1]>-1.8:continue
 X.append(Q);RGB.append(np.median([colors[i][k]for i,k in obs],axis=0));ll=[int(labs[i][k])for i,k in obs];L.append(max(set(ll),key=ll.count));counts.append(len(obs));err.append(np.median(e));loo.append(np.median(lo));bas.append(base)
X=np.array(X).reshape(-1,3);RGB=np.array(RGB).reshape(-1,3);L=np.array(L);counts=np.array(counts);err=np.array(err);loo=np.array(loo);bas=np.array(bas)
G=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');d=cKDTree(G['cameraPath']).query(X[:,[0,2]])[0];ok=d>4.;X=X[ok];RGB=RGB[ok];L=L[ok];counts=counts[ok];err=err[ok];loo=loo[ok];bas=bas[ok]
np.savez_compressed(D/'lower-features-private.npz',xyz=X,rgb=RGB,label=L,distinctCameras=counts,medianReprojectionPx=err,medianLOOPx=loo,baselineM=bas)
rep={'trainingCameras':len(ids),'qualifiedPairEdges':len(edges),'acceptedThreeViewTracks':len(X),'medianReprojectionPx':float(np.median(err))if len(X)else None,'medianLOOPx':float(np.median(loo))if len(X)else None,'YQuantiles':np.percentile(X[:,1],[0,10,50,90,100]).tolist()if len(X)else [],'labelCounts':{str(i):int((L==i).sum())for i in [0,1,9]},'limits':'Training-only multiview sparse static ground features, geometric LOO not independent photo validation. No verified continuous path.'};(D/'lower-features-1603-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
