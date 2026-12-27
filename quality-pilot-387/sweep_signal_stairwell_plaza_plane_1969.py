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
coarse=[]
for z in np.arange(-3.35,-2.34,.05):
 for al in np.arange(-.12,.121,.03):
  for cr in np.arange(-.12,.121,.03):
   out=evaluate(z,al,cr);coarse.append((*out,float(z),float(al),float(cr)))
coarse.sort();best=coarse[0];print('top',coarse[:5],flush=True)
_,_,_,_,z,a0,b0=best
fine=[]
for Z in np.arange(z-.05,z+.051,.0125):
 for A in np.arange(a0-.03,a0+.031,.0075):
  for B in np.arange(b0-.03,b0+.031,.0075):
   out=evaluate(Z,A,B);fine.append((*out,float(Z),float(A),float(B)))
fine.sort();best=fine[0];score,N,mae,corr,z,a0,b0=best
baseline=[float(np.median(F[:,1])),0.,0.];test=[evaluate(*baseline,(68,69)),evaluate(z,a0,b0,(68,69))]
rep={'trainingPair':[67,68],'thirdTrainingPhoto':69,'searchVolumeM':[-4,7,.35,5.6],'bestPlaneHeightAtOriginM':z,'alongSlope':a0,'crossSlope':b0,'trainingOverlapSamples':N,'trainingMAE':mae,'trainingCorrelation':corr,'baselineFlatRailFootPlane':baseline,'referencePair68_69Baseline':test[0],'referencePair68_69Fitted':test[1],'limits':'Actual masked source RGB, two-view plane sweep. Third training image not used in fitting. Fixed final reserves not accessed. Support mask area and texture ambiguities may affect estimated slope.'}
print(rep,flush=True);(O/'stairwell-plaza-plane-sweep-public.json').write_text(json.dumps(rep,indent=2))
