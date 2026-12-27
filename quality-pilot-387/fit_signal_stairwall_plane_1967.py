"""Triangulate the actual stairwell wall from native close-range static features.
Training source masks restrict to signs, grilles and stone wall. Fit a vertical
plane from cross-view correspondences; no near-field whole-photo reserves used."""
import json,cv2,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
cv2.setNumThreads(5)
O=Path('journey-expansion-1493/signal-near-rail-1967');frames=json.load(open(O/'wall-detail-camera-frames-private.json'))
# Conservative training-photo wall patches in 900x600 thumbnail coordinate system.
polys={63:[[596,222],[743,157],[744,245],[607,303]],65:[[640,312],[898,278],[898,370],[640,424]],67:[[296,317],[811,367],[776,520],[290,423]],68:[[315,289],[754,414],[734,547],[302,397]]}
sift=cv2.SIFT_create(nfeatures=6500,contrastThreshold=.008,edgeThreshold=16)
D={}
for i,poly in polys.items():
 im=cv2.imread(str(O/f'wall-view{i}-private.jpg'));g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);m=np.zeros(g.shape,np.uint8);cv2.fillConvexPoly(m,np.array(poly,np.int32)*2,255);kp,desc=sift.detectAndCompute(g,m);D[i]=(np.array([k.pt for k in kp]),desc)
def mat(i):
 q=frames[str(i)];A=np.array(q['frame']);C=np.array(q['C']);F=q['F'];K=np.array([[F,0,q['W']/2],[0,F,q['H']/2],[0,0,1.]])
 return K@np.c_[A,-A@C],C,A,K
bf=cv2.BFMatcher(cv2.NORM_L2);pts=[];obs=[];report=[]
for j,i in enumerate(D):
 for k in list(D)[j+1:]:
  a,ad=D[i];b,bd=D[k];good=[(m.queryIdx,m.trainIdx)for m,n in bf.knnMatch(ad,bd,k=2)if m.distance<.76*n.distance]
  if len(good)<8:continue
  p,q=np.array(good).T;x,y=a[p],b[q];H,hm=cv2.findHomography(x,y,cv2.RANSAC,4.5)
  if H is None:continue
  hm=hm.ravel()>0;P,C,A,K=mat(i);P2,C2,A2,K2=mat(k)
  v=cv2.triangulatePoints(P,P2,x.T,y.T);v=(v[:3]/v[3]).T
  def projection(M,v):
   g=np.c_[v,np.ones(len(v))]@M.T;return g[:,:2]/g[:,2,None],g[:,2]
  px,z=projection(P,v);py,z2=projection(P2,v);e=np.linalg.norm(px-x,axis=1)+np.linalg.norm(py-y,axis=1)
  ok=hm&(e<9)&(z>1)&(z<35)&(z2>1)&(z2<35)&(v[:,1]>-10)&(v[:,1]<1)
  pts.extend(v[ok]);obs.extend([{'a':i,'b':k,'px':aa.tolist(),'py':bb.tolist(),'sumReprojectionPx':float(ee)}for aa,bb,ee in zip(x[ok],y[ok],e[ok])])
  report.append({'rows':[i,k],'ratioMatches':len(good),'homographyInliers':int(hm.sum()),'calibratedTriangulated':int(ok.sum()),'medianSummedReprojectionPixels':float(np.median(e[ok]))if ok.any()else None})
  print(report[-1],flush=True)
P=np.array(pts);assert len(P)>10
X=P[:,[0,2]];rng=np.random.default_rng(1967);best=None
for _ in range(1800):
 a,b=X[rng.choice(len(X),2,replace=False)];d=b-a
 if np.linalg.norm(d)<.7:continue
 n=np.array([-d[1],d[0]])/np.linalg.norm(d);t=n@a;err=abs(X@n-t);ok=err<.16
 score=ok.sum()
 if best is None or score>best[0]:best=(score,n,t,ok)
_,n,t,ok=best
# Fit vertical plane robustly from consistent matched static points.
v=X[ok];center=v.mean(0);_,_,U=np.linalg.svd(v-center,full_matrices=False);n=U[-1];t=n@center
# orient wall normal toward west-side camera, away from the river
if n@(np.mean([np.array(frames[str(i)]['C'])[[0,2]]for i in D],axis=0)-center)<0:n=-n;t=-t
res=abs(X@n-t);ok=res<.19;along=np.array([-n[1],n[0]]);origin=np.array([center[0],float(np.median(P[ok,1])),center[1]])
origin[[0,2]]+=n*(t-origin[[0,2]]@n)
np.savez_compressed(O/'stairwall-plane-private.npz',world=P,planeNormalXZ=n,planeD=t,origin=origin,alongXZ=along,inlier=ok)
(O/'stairwall-feature-observations-private.json').write_text(json.dumps(obs))
rep={'pairResults':report,'triangulatedPoints':len(P),'planeInliers':int(ok.sum()),'medianInlierDistanceM':float(np.median(res[ok])),'p90InlierDistanceM':float(np.percentile(res[ok],90)),'normalXZ':n.tolist(),'planeOffset':float(t),'origin':origin.tolist(),'alongXZ':along.tolist(),'inlierHeightRange':np.percentile(P[ok,1],[2,98]).tolist(),'inlierAlongRange':np.percentile((X[ok]-origin[[0,2]])@along,[2,98]).tolist(),'limits':'Training-only calibrated wall static feature plane. Multiple pair observations may share features; exact wall and individual sign/vent bounds still need validation.'}
(O/'stairwall-plane-public.json').write_text(json.dumps(rep,indent=2));print(rep)
