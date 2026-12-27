"""Adjacent upper plaza plane from actual calibrated training photos only.
Feature tracks must be geometrically consistent and observed in >=3 cameras.
The post-triangulated rail defines a search volume but not the fitted slope.
Final reserve photographs are not read."""
import cv2,numpy as np,json,itertools
from pathlib import Path
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'));F=np.load(O/'stairwall-guard-post-triangulated-private.npz')['foot'];c=F[:5].mean(0);axis=np.mean(np.diff(F,axis=0),axis=0);axis[1]=0;axis/=np.linalg.norm(axis);n=np.array([axis[2],0,-axis[0]])
rows=[63,65,67,68,69];cv2.setNumThreads(3);sift=cv2.SIFT_create(nfeatures=9000,contrastThreshold=.018,edgeThreshold=16);data={}
def project(i,P):
 q=f[str(i)];A=np.array(q['frame']);C=np.array(q['C']);co=(P-C)@A.T;return co[:,:2]/co[:,2,None]*q['F']+[q['W']/2,q['H']/2]
def ray(i,p):
 q=f[str(i)];A=np.array(q['frame']);C=np.array(q['C']);r=np.c_[p-[q['W']/2,q['H']/2],np.full(len(p),q['F'])]@A;r/=np.linalg.norm(r,axis=1)[:,None];return C,r
# Include possible adjacent platform elevations +-0.7m in projected search hull.
corners=np.array([c+u*axis+d*n+np.array([0,h-c[1],0.])for u,d,h in itertools.product([-6,10],[-.2,7.8],[-3.8,-1.8])])
for i in rows:
 im=cv2.imread(str(O/f'wall-view{i}-private.jpg'));p=project(i,corners);mask=np.zeros(im.shape[:2],np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(np.int32(np.clip(p,[-500,-500],[im.shape[1]+500,im.shape[0]+500]))),255)
 kp,ds=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);pix=np.array([k.pt for k in kp]);C,R=ray(i,pix);data[i]=(pix,ds,C,R);print(i,len(kp),flush=True)
parent={};members={}
def find(a):
 if a not in parent:parent[a]=a;members[a]={a[0]:a[1]}
 if parent[a]!=a:parent[a]=find(parent[a])
 return parent[a]
matches=[];bf=cv2.BFMatcher(cv2.NORM_L2)
for i,j in itertools.combinations(rows,2):
 p,d,C,R=data[i];q,e,D,S=data[j];m=bf.knnMatch(d,e,k=2);r=bf.knnMatch(e,d,k=2);reverse={k.queryIdx:k.trainIdx for k,l in r if k.distance<.77*l.distance};cand=[(k.queryIdx,k.trainIdx,k.distance)for k,l in m if k.distance<.77*l.distance and reverse.get(k.trainIdx)==k.queryIdx]
 if not cand:continue
 a=np.array([z[0]for z in cand]);b=np.array([z[1]for z in cand]);u=R[a];v=S[b];cos=(u*v).sum(1);delta=D-C;du=u@delta;dv=v@delta;den=1-cos*cos;z1=(du-cos*dv)/np.maximum(den,1e-9);z2=(cos*du-dv)/np.maximum(den,1e-9)
 P1=C+z1[:,None]*u;P2=D+z2[:,None]*v;P=(P1+P2)/2;err=np.linalg.norm(P1-P2,axis=1)
 local=(P-c);along=local@axis;side=local@n;valid=(den>.001)&(z1>1)&(z2>1)&(err<.09)&(along>-6.3)&(along<10.3)&(side>-.35)&(side<8.0)&(P[:,1]>-4.0)&(P[:,1]<-1.2)
 ee1=np.linalg.norm(project(i,P)-p[a],axis=1);ee2=np.linalg.norm(project(j,P)-q[b],axis=1);valid&=(ee1<2.0)&(ee2<2.0)
 for k in np.flatnonzero(valid):matches.append((float(ee1[k]+ee2[k]+err[k]*4), (i,int(a[k])),(j,int(b[k]))))
 print('pair',i,j,len(cand),int(valid.sum()),flush=True)
for score,a,b in sorted(matches):
 A=find(a);B=find(b)
 if A==B:continue
 if set(members[A])&set(members[B]):continue
 parent[B]=A;members[A].update(members.pop(B))
P=[];errs=[];counts=[]
for track in members.values():
 if len(track)<3:continue
 A=[];v=[]
 for i,k in track.items():
  C=data[i][2];r=data[i][3][k];M=np.eye(3)-np.outer(r,r);A.append(M);v.append(M@C)
 X=np.linalg.solve(sum(A),sum(v));err=np.array([np.linalg.norm(project(i,X[None])[0]-data[i][0][k])for i,k in track.items()])
 if err.max()<2.5:P.append(X);errs.append(float(np.median(err)));counts.append(len(track))
if not P:
 rep={'trainingViews':rows,'threeViewTracks':0,'acceptedPairMatches':len(matches),'limits':'Insufficient three-camera corroboration under calibrated geometric and search-volume gates; no plane fitted or selected.'}
 print(rep);(O/'stairwell-upper-plaza-stereo-public.json').write_text(json.dumps(rep,indent=2));raise SystemExit(0)
P=np.array(P);U=(P-c)@axis;V=(P-c)@n;Y=P[:,1];print('tracks',len(P),'range',np.min(P,axis=0),np.max(P,axis=0),flush=True)
# Ground in a strip at least 30cm beyond near guard. RANSAC in height;
# rail bars and stationary pedestrians are not silently accepted.
q=(V>.30)&(V<5.9)&(U>-5.8)&(U<9.8)&(Y>-3.65)&(Y<-2.15);M=np.c_[U[q],V[q],np.ones(q.sum())];z=Y[q];rng=np.random.default_rng(1969);best=None
for _ in range(1800):
 idx=rng.choice(len(z),3,replace=False);A=M[idx]
 if abs(np.linalg.det(A))<.03:continue
 model=np.linalg.solve(A,z[idx])
 if np.linalg.norm(model[:2])>.20:continue
 residual=np.abs(M@model-z);good=residual<.085
 if best is None or good.sum()>best[0]:best=(int(good.sum()),model,good)
assert best is not None and best[0]>=10
_,fit,good=best
for _ in range(3):
 fit=np.linalg.lstsq(M[good],z[good],rcond=None)[0];res=abs(M@fit-z);good=res<.085
ids=np.flatnonzero(q)[good];np.savez_compressed(O/'stairwell-upper-plaza-stereo-private.npz',points=P,counts=counts,errors=errs,inliers=ids,plane=fit,origin=c,along=axis,normal=n)
rep={'trainingViews':rows,'threeViewTracks':len(P),'medianTrackErrorPixelsNative':float(np.median(errs)),'candidateGroundTracks':int(q.sum()),'planeInliers':len(ids),'planeLocalCoefficients':fit.tolist(),'medianPlaneResidualM':float(np.median(res[good])),'alongRangeM':[float(U[ids].min()),float(U[ids].max())],'sideRangeM':[float(V[ids].min()),float(V[ids].max())],'limits':'Existing source poses, matched static image features; RANSAC plane near actual rail on adjacent upper plaza. Separate reserve photos not read.'}
print(rep);(O/'stairwell-upper-plaza-stereo-public.json').write_text(json.dumps(rep,indent=2))
