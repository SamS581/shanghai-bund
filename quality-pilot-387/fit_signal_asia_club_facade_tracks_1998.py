"""Multi-view sparse architectural feature triangulation near source-backed
front wall planes. Estimate vertical plane offset/orientation only from
separate training cameras. Reserve whole panoramas are excluded."""
from pathlib import Path
import cv2,numpy as np,json
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];D=json.loads((R/'asia-club-training-camera-private.json').read_text());rng=np.random.default_rng(1998);rows=[49,50,51,54,55,56];sift=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.016,edgeThreshold=12);bf=cv2.BFMatcher()
def ray(uv,A,K):
 p=np.c_[(uv-K[:2,2])/K[0,0],np.ones(len(uv))]@A;return p/np.linalg.norm(p,axis=1,keepdims=True)
def proj(p,c,A,K):
 q=(p-c)@A.T;return q[:,:2]/q[:,2,None]*K[0,0]+K[:2,2]
pub={};priv={}
for g,a in D.items():
 V=np.array(a['vertices']);K=np.array(a['K']);basis={i:np.array(a['frame'][str(i)])for i in rows};old=V[:,[0,2]];ctr=old.mean(0);_,_,v=np.linalg.svd(old-ctr);t=v[0];normal=np.array([-t[1],t[0]]);off=ctr@normal;F={}
 for i in rows:
  im=cv2.imread(str(R/f'asia-club-wall{g}-training{i}-private.jpg'));uv=proj(V,C[i],basis[i],K);h,w=im.shape[:2];poly=cv2.convexHull(np.rint(uv).astype(np.int32));mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,poly,255);mask=cv2.dilate(mask,np.ones((81,81),np.uint8))
  color=im[...,::-1].astype(float)/255;r,gg,b=color.transpose(2,0,1);lum=color@np.array([.2126,.7152,.0722]);fol=(gg>r*.90)&(gg>b*1.13)&(lum<.42);mask[fol]=0
  # Keep the upper facade above the most occluded lower part.
  maxy=float(np.percentile(uv[:,1],100));miny=float(np.percentile(uv[:,1],0));yy=np.arange(h)[:,None];mask[(yy>miny+(maxy-miny)*.72).repeat(w,1)]=0
  kp,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);F[i]=(np.array([k.pt for k in kp]),desc)
  print(g,i,len(kp),flush=True)
 pts=[];links=[];observations=[]
 for ai,i in enumerate(rows):
  for j in rows[ai+1:]:
   if np.linalg.norm(C[j]-C[i])<2.:continue
   ui,di=F[i];uj,dj=F[j]
   if di is None or dj is None or len(di)<2 or len(dj)<2:continue
   aa=bf.knnMatch(di,dj,k=2);bb=bf.knnMatch(dj,di,k=2);rev={m.queryIdx:m.trainIdx for m,n in bb if m.distance<.73*n.distance};pair=np.array([(m.queryIdx,m.trainIdx)for m,n in aa if m.distance<.73*n.distance and rev.get(m.trainIdx)==m.queryIdx])
   if not len(pair):continue
   u1=ui[pair[:,0]];u2=uj[pair[:,1]];r1=ray(u1,basis[i],K);r2=ray(u2,basis[j],K);base=C[j]-C[i];dot=(r1*r2).sum(1);de=1-dot**2;g1=r1@base;g2=r2@base;ta=(g1-dot*g2)/np.maximum(de,1e-10);tb=(dot*g1-g2)/np.maximum(de,1e-10);p1=C[i]+ta[:,None]*r1;p2=C[j]+tb[:,None]*r2;p=(p1+p2)/2;sep=np.linalg.norm(p1-p2,axis=1);angle=np.rad2deg(np.arccos(np.clip(dot,-1,1)))
   horiz=p[:,[0,2]];along=horiz@t;planeDist=np.abs(horiz@normal-off)
   good=(ta>5)&(tb>5)&(angle>1.4)&(sep<.45)&(planeDist<9)&(along>np.min(old@t)-5)&(along<np.max(old@t)+5)&(p[:,1]>V[:,1].min()+1)&(p[:,1]<V[:,1].max()+5)
   for pp,k in zip(p[good],np.flatnonzero(good)):
    pts.append(pp);links.append([i,j,float(angle[k]),float(sep[k])]);observations.append([u1[k].tolist(),u2[k].tolist()])
 P=np.array(pts);L=np.array(links);assert len(P)>=10,(g,len(P));X=P[:,[0,2]]
 best=None
 for _ in range(1800):
  ix=rng.choice(len(X),2,replace=False);delta=X[ix[1]]-X[ix[0]]
  if np.linalg.norm(delta)<4:continue
  tt=delta/np.linalg.norm(delta);nn=np.array([-tt[1],tt[0]])
  if nn@normal<0:nn=-nn
  if nn@normal<np.cos(np.deg2rad(20)):continue
  o=X[ix[0]]@nn;err=np.abs(X@nn-o);count=int(np.count_nonzero(err<.6))
  key=(count,-float(np.median(err[err<.6])))
  if best is None or key>best[0]:best=(key,nn,o)
 assert best is not None
 _,nn,o=best;mask=np.abs(X@nn-o)<.7
 theta=np.arctan2(nn[1],nn[0]);fit=least_squares(lambda p: (X[mask]-ctr)@np.array([np.cos(p[0]),np.sin(p[0])])-p[1],[theta,o-ctr@nn],loss='soft_l1',f_scale=.25).x;newn=np.array([np.cos(fit[0]),np.sin(fit[0])]);newo=fit[1]+ctr@newn;err=np.abs(X@newn-newo);sel=err<.65
 rep={'triangulatedMatches':len(P),'planeSupport':int(sel.sum()),'uniquePointCells':len(np.unique(np.round(P[sel]/.35).astype(int),axis=0)),'pairsSupporting':len(np.unique(L[sel,:2],axis=0)),'medianRaySeparationM':float(np.median(L[sel,3])),'medianConvergenceDeg':float(np.median(L[sel,2])),'priorPlaneMedianDistanceM':float(np.median(np.abs(X[sel]@normal-off))),'fittedPlaneMedianDistanceM':float(np.median(err[sel])),'centerOffsetM':float(newo-ctr@newn),'orientationChangeDeg':float(np.rad2deg(np.arccos(np.clip(normal@newn,-1,1))))}
 pub[g]=rep;priv[g]={'normal':newn.tolist(),'offset':float(newo),'priorNormal':normal.tolist(),'priorOffset':float(off),'points':P[sel].tolist(),'pairs':L[sel].tolist()};print('wall',g,rep,flush=True)
(R/'asia-club-facade-tracks-public.json').write_text(json.dumps({'limits':'Training-only sparse stereo feature fits to approximate vertical wall plane; architectural relief and pose uncertainty retained. No source holdouts used; candidate not selected until independent renders.','walls':pub},indent=2));(R/'asia-club-facade-tracks-private.json').write_text(json.dumps(priv))
