"""Masked training-photo plane sweep on the actual upper plaza paving.
Use two views for fitting, third training photo for generalization. Source
support masks exclude near and far rails; final whole reserve images unused."""
import cv2,numpy as np,json
from pathlib import Path
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'));F=np.load(O/'stairwall-guard-post-triangulated-private.npz')['foot'];c=F[:5].mean(0);a=np.mean(np.diff(F,axis=0),axis=0);a[1]=0;a/=np.linalg.norm(a);n=np.array([a[2],0,-a[0]])
polys={67:[[344,221],[379,218],[625,244],[647,250],[638,272],[354,235]],68:[[365,215],[420,218],[653,275],[668,297],[368,235]],69:[[338,216],[368,210],[578,271],[591,303],[335,234]]}
rows=[67,68,69];img={};masks={};cv2.setNumThreads(3)
for i in rows:
 im=cv2.resize(cv2.imread(str(O/f'wall-view{i}-private.jpg')),(900,600),interpolation=cv2.INTER_AREA);img[i]=im.astype('float32');mask=np.zeros((600,900),np.uint8);cv2.fillConvexPoly(mask,np.array(polys[i],np.int32),255);masks[i]=cv2.erode(mask,np.ones((3,3),np.uint8))
U,V=np.meshgrid(np.arange(-4.0,7.01,.075),np.arange(.35,5.6,.075));U=U.ravel();V=V.ravel();P=c+U[:,None]*a+V[:,None]*n
def view(i,Q):
 q=f[str(i)];A=np.array(q['frame']);C=np.array(q['C']);p=(Q-C)@A.T;xy=(p[:,:2]/p[:,2,None]*q['F']+[q['W']/2,q['H']/2])*.5
 x=xy[:,0].astype(np.float32).reshape(-1,1);y=xy[:,1].astype(np.float32).reshape(-1,1);colors=cv2.remap(img[i],x,y,cv2.INTER_LINEAR)[:,0,:];valid=(cv2.remap(masks[i],x,y,cv2.INTER_NEAREST)[:,0]>0)&(p[:,2]>0)
 return colors,valid
def evaluate(z,al,cr,which=(67,68),allpixels=False):
 Q=P.copy();Q[:,1]=z+al*U+cr*V;A,ma=view(which[0],Q);B,mb=view(which[1],Q);valid=ma&mb
 if valid.sum()<120:return 1e6,int(valid.sum()),0,0
 X=A[valid];Y=B[valid];delta=np.abs(X-Y).mean(1);g1=X.mean(1);g2=Y.mean(1)
 corr=np.corrcoef(g1,g2)[0,1] if np.std(g1)>1 and np.std(g2)>1 else 0.0
 # Penalize declining overlap and discrepancies in the actual painted
 # stripe/stone color; no optimised per-view color corrections.
 score=float(np.mean(np.minimum(delta,50)))+5*(1-corr)+90/np.sqrt(valid.sum())
 return score,int(valid.sum()),float(delta.mean()),float(corr)

# Physical prior from independently triangulated near and far guard feet
# after observed/inferred curb and near foot offsets.
prior=np.load(O/'stairwell-platform-edge-plane-private.npz')['fit'];z0=float(prior[2]);a0=float(prior[0]);b0=float(prior[1]);baseline=evaluate(z0,a0,b0);baseValidation=evaluate(z0,a0,b0,(68,69))
results=[]
for z in np.arange(z0-.12,z0+.121,.025):
 for al in np.arange(a0-.04,a0+.041,.01):
  for cr in np.arange(b0-.04,b0+.041,.01):
   r=evaluate(z,al,cr)
   penalty=((z-z0)/.12)**2*.9+((al-a0)/.04)**2*.6+((cr-b0)/.04)**2*.6
   results.append((r[0]+penalty,*r,float(z),float(al),float(cr)))
results.sort();_,score,N,mae,corr,z,al,cr=results[0];val=evaluate(z,al,cr,(68,69))
rep={'edgePriorPlane':[z0,a0,b0],'edgePriorTraining':baseline,'edgePriorThirdTrainingPhoto':baseValidation,'candidatePlane':[z,al,cr],'candidateTraining':[score,N,mae,corr],'candidateThirdTrainingPhoto':val,'limits':'Direct physical edge fit supplied bounded height/slope prior. Source mask photo agreement evaluated on actual training pair and a third training photo, no final reserve appearance. Ground shape remains inferred until physical cell validation.'}
print(rep,flush=True);(O/'stairwell-platform-constrained-sweep-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'stairwell-platform-constrained-sweep-private.npz',prior=[z0,a0,b0],candidate=[z,al,cr])
