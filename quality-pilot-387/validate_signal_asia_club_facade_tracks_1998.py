"""Independent source-photo wall-plane validation. The two wholly withheld
panoramas enter only evaluation; generic broad wall bounds and calibrated
ray gates are fixed independently of the candidate plane."""
from pathlib import Path
import cv2,numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];D=json.loads((R/'asia-club-training-camera-private.json').read_text());fits=json.loads((R/'asia-club-facade-tracks-private.json').read_text());sift=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.016,edgeThreshold=12);bf=cv2.BFMatcher()
def ray(uv,A,K):
 p=np.c_[(uv-K[:2,2])/K[0,0],np.ones(len(uv))]@A;return p/np.linalg.norm(p,axis=1,keepdims=True)
def proj(p,c,A,K):
 q=(p-c)@A.T;return q[:,:2]/q[:,2,None]*K[0,0]+K[:2,2]
out={};priv={}
for g,a in D.items():
 V=np.array(a['vertices']);K=np.array(a['K']);q=fits[g];oldn=np.array(q['priorNormal']);oldo=q['priorOffset'];newn=np.array(q['normal']);newo=q['offset'];t=np.array([-oldn[1],oldn[0]]);along=V[:,[0,2]]@t
 F={};frames={}
 for i in [49,50,51,54,55,56,52,53]:
  A=np.array(a['frame'][str(i)]);frames[i]=A;part='reserve'if i in [52,53]else 'training';im=cv2.imread(str(R/f'asia-club-wall{g}-{part}{i}-private.jpg'));uv=proj(V,C[i],A,K);H,W=im.shape[:2];p=cv2.convexHull(np.rint(uv).astype(np.int32));mask=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(mask,p,255);mask=cv2.dilate(mask,np.ones((81,81),np.uint8));rgb=im[...,::-1].astype(float)/255;r,gg,b=rgb.transpose(2,0,1);lum=rgb@np.array([.2126,.7152,.0722]);mask[(gg>r*.90)&(gg>b*1.13)&(lum<.42)]=0;lo,hi=np.min(uv[:,1]),np.max(uv[:,1]);mask[(np.arange(H)[:,None]>lo+(hi-lo)*.72).repeat(W,1)]=0
  kp,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);F[i]=(np.array([x.pt for x in kp]),desc)
 report={};private={}
 for i in [52,53]:
  P=[];pairs=[];reserveUV=[]
  for j in [49,50,51,54,55,56]:
   if np.linalg.norm(C[j]-C[i])<2.:continue
   ui,di=F[i];uj,dj=F[j]
   if di is None or dj is None or len(di)<2 or len(dj)<2:continue
   A=bf.knnMatch(di,dj,k=2);B=bf.knnMatch(dj,di,k=2);rev={m.queryIdx:m.trainIdx for m,n in B if m.distance<.73*n.distance};pairs0=np.array([(m.queryIdx,m.trainIdx)for m,n in A if m.distance<.73*n.distance and rev.get(m.trainIdx)==m.queryIdx])
   if not len(pairs0):continue
   u1=ui[pairs0[:,0]];u2=uj[pairs0[:,1]];r1=ray(u1,frames[i],K);r2=ray(u2,frames[j],K);base=C[j]-C[i];dot=(r1*r2).sum(1);den=1-dot**2;g1=r1@base;g2=r2@base;ta=(g1-dot*g2)/np.maximum(den,1e-10);tb=(dot*g1-g2)/np.maximum(den,1e-10);p1=C[i]+ta[:,None]*r1;p2=C[j]+tb[:,None]*r2;p=(p1+p2)/2;sep=np.linalg.norm(p1-p2,axis=1);angle=np.rad2deg(np.arccos(np.clip(dot,-1,1)));x=p[:,[0,2]];av=x@t
   ok=(ta>5)&(tb>5)&(angle>1.4)&(sep<.40)&(np.abs(x@oldn-oldo)<4.5)&(av>along.min()-3)&(av<along.max()+3)&(p[:,1]>V[:,1].min()+1)&(p[:,1]<V[:,1].max()+4)
   for pp,k in zip(p[ok],np.flatnonzero(ok)):P.append(pp);pairs.append(j);reserveUV.append(u1[k])
  P=np.array(P);uv=np.array(reserveUV)
  if len(P)==0:report[str(i)]={'matchedPoints':0};continue
  # Fuse repeated heldout feature matches to prevent one point dominating.
  cell=np.round(uv/3).astype(int);_,ind=np.unique(cell,axis=0,return_index=True);P=P[ind];uv=uv[ind];x=P[:,[0,2]];old=np.abs(x@oldn-oldo);new=np.abs(x@newn-newo)
  report[str(i)]={'matchedPoints':len(P),'priorMedianM':float(np.median(old)),'candidateMedianM':float(np.median(new)),'priorWithin1M':float(np.mean(old<1)),'candidateWithin1M':float(np.mean(new<1))};private[str(i)]={'points':P.tolist(),'sourceUV':uv.tolist(),'priorDistanceM':old.tolist(),'candidateDistanceM':new.tolist()}
  print(g,i,report[str(i)],flush=True)
 out[g]=report;priv[g]=private
(R/'asia-club-facade-reserve-public.json').write_text(json.dumps({'limits':'Whole-photo held-out source calibration, matched reserve points triangulated independently with training photos. Broad prior wall bounds only; candidate not used to filter. Architectural relief means not all points lie on one plane.','walls':out},indent=2));(R/'asia-club-facade-reserve-private.json').write_text(json.dumps(priv))
