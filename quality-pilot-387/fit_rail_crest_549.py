"""Fit continuous lateral rail crest correction using multi-view actual
native image line evidence. Train only; reserved whole-photo holdout scoring
is separate and fixed. Estimated hypothesis, not measured rail scan.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');base=np.array(json.load(open(p/'rail-crest-current-549-private.json')));z=base[:,0];x=base[:,1];y=base[:,2]
offsets=np.arange(-1.4,1.401,.1);zero=int(np.argmin(abs(offsets)));N=len(z);K=len(offsets);X=x[:,None]+offsets[None,:];P=np.stack([X,np.broadcast_to(y[:,None]-.035,X.shape),np.broadcast_to(z[:,None],X.shape)],-1)
poses=json.load(open('capture/poses.json'))['poses'];lamps=np.array([q['lightPosition'] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);lampZ=-lamps[:,1];locked=np.min(abs(z[:,None]-lampZ),axis=1)<.65
def project(r,shape):
 H,W=shape;n=np.linalg.norm(r,axis=-1);return (np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*W/(2*np.pi)-.5,(.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*H-.5
def bilinear(I,u,v):
 H,W=I.shape;xx=np.floor(u).astype(int);yy=np.clip(np.floor(v).astype(int),0,H-1);du=u-np.floor(u);dv=np.clip(v-yy,0,1)
 return (1-dv)*((1-du)*I[yy,xx%W]+du*I[yy,(xx+1)%W])+dv*((1-du)*I[np.minimum(yy+1,H-1),xx%W]+du*I[np.minimum(yy+1,H-1),(xx+1)%W])
def evidence(role):
 sums=np.zeros((N,K),'f4');weights=np.zeros((N,K),'f4');votes=np.zeros((N,K),'u2');validCount=np.zeros((N,K),'u2')
 for i,q in enumerate(q for q in poses if q['role']==role):
  C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld']);near=np.flatnonzero((abs(z-C[2])<18)&(x-C[0]>.8)); 
  if len(near)==0:continue
  root=Path('native-route-train' if role=='train' else 'native-route-holdout');im=Image.open(root/(q['id']+'.jpg')).convert('L');im=im.resize((3840,1920),Image.Resampling.LANCZOS);I=np.array(im,dtype='f4')/255
  L=np.array(Image.open(Path('capture')/role/(q['id']+'-labels.png')))
  pts=P[near];d=pts-C;dist=np.linalg.norm(d,axis=-1)
  def samples(dy):
   a=pts.copy();a[:,:,1]+=dy;r=(a-C)@R;u,v=project(r,I.shape);return bilinear(I,u,v)
  center=samples(0);above=samples(.12);higher=samples(.23);below=samples(-.12)
  lu,lv=project(d@R,L.shape);lab=L[np.clip(np.rint(lv).astype(int),0,L.shape[0]-1),np.rint(lu).astype(int)%L.shape[1]]
  good=(dist<16)&(dist>2.2)&(~np.isin(lab,[5,6,7,10,11,12,13,14,15,16,17,18,255]))
  # Rail steel appears dark relative to actual river/background; require one
  # positive line-edge response above rather than arbitrary dark pixel.
  contrast=np.clip((np.maximum(above,higher)-center)/.12,0,1)
  belowContrast=np.clip((below-center)/.12,0,1)
  sc=(.75*contrast+.25*belowContrast)*np.clip((.64-center)/.40,0,1)
  w=good*(np.clip((x[near,None]-C[0])/dist,.05,1.)**.7)/(dist+2)**.4
  sums[near]+=sc*w;weights[near]+=w;votes[near]+=np.uint16(good&(sc>.42));validCount[near]+=good
  if i%30==0:print(role,i,flush=True)
 return sums/np.maximum(weights,1e-8),votes,validCount
train,votes,valid=evidence('train')
# Require multi-view support, penalize unsupported and prior displacement.
cost=-train+.04*abs(offsets)[None,:]+.17*(votes<3)+.10*(valid<4)
cost[locked,:]+=10*(abs(offsets)[None,:]>.01)
cost[(valid.max(1)<4),:]+=5*(abs(offsets)[None,:]>.01)
# DP path through neighbor differences; a 0.2 m sample can move <=0.2 m laterally.
dp=cost[0].copy();prev=np.zeros((N,K),'i2')
for i in range(1,N):
 C=dp[:,None]+.16*abs(offsets[:,None]-offsets[None,:]) + (abs(offsets[:,None]-offsets[None,:])>.201)*3
 prev[i]=np.argmin(C,axis=0);dp=cost[i]+C.min(0)
j=np.zeros(N,'i4');j[-1]=dp.argmin()
for i in range(N-1,0,-1):j[i-1]=prev[i,j[i]]
raw=offsets[j];smooth=gaussian_filter1d(raw,1.5);smooth[locked]=0
# No selection from holdout; compare nearest grid offset to existing 0.
fit=np.argmin(abs(smooth[:,None]-offsets[None,:]),axis=1);ii=np.arange(N)
sel=(abs(smooth)>.1)&(votes[ii,fit]>=3)&(valid[ii,fit]>=4)&(train[ii,fit]>train[ii,zero]+.035)
print('fit support before heldout',int(sel.sum()),flush=True)
test,tvotes,tvalid=evidence('holdout')
evalmask=sel&(tvalid[ii,fit]>=2)&(tvalid[ii,zero]>=2)
rep={'railSamples':N,'candidateChangedSamples':int(sel.sum()),'candidateChangedLengthM':float(sel.sum()*.2),'medianCandidateShiftM':float(np.median(abs(smooth[sel]))) if sel.any() else 0.,'wholePhotoHoldoutSupportedChangedSamples':int(evalmask.sum()),'trainingLineEvidenceBefore':float(train[ii[sel],zero].mean()) if sel.any() else None,'trainingLineEvidenceAfter':float(train[ii[sel],fit[sel]].mean()) if sel.any() else None,'holdoutLineEvidenceBefore':float(test[ii[evalmask],zero].mean()) if evalmask.any() else None,'holdoutLineEvidenceAfter':float(test[ii[evalmask],fit[evalmask]].mean()) if evalmask.any() else None,'limits':'Image line score is a hypothesis, not measured 3D ground truth. Require independent actual rendered inspection, preserve lamp anchors, do not select if weak. No heldout colors used in fit.'}
(p/'rail-crest-549-report.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(p/'rail-crest-549-private.npz',z=z,baseX=x,baseY=y,offset=smooth,trainSupport=sel,holdoutSupport=evalmask,trainScore=train,testScore=test);print(rep,flush=True)
