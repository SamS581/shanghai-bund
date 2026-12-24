"""Estimate cross-time 2D similarity from actual pavement stripe geometry.
Repeated stripes can generate ambiguous minima: report alternatives and use
held-out visual evidence rather than treating an optimized correlation as truth.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import differential_evolution,minimize
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('atlas',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
m=json.load(open(a.atlas/'report.json'));b=np.array(m['boundsXZ']);step=m['texelM'];day=np.asarray(Image.open(a.atlas/'plaza-day-observed.png').convert('RGBA'));dusk=np.asarray(Image.open(a.atlas/'dusk-atlas-unaligned.png').convert('RGBA'))
# Focus known mutually supported stone-paving in the interior, not projected railing/people.
# Smooth stone intensity at ~0.16m and remove missing-edge halos.
def prep(im):
 mask=np.uint8(im[:,:,3]>250);gray=np.mean(im[:,:,:3],axis=2).astype('f4')/255;den=cv2.GaussianBlur(mask.astype('f4'),(0,0),3);sm=cv2.GaussianBlur(gray*mask,(0,0),3)/np.maximum(den,1e-6)
 ok=cv2.erode(mask,np.ones((9,9),np.uint8))>0
 # local contrast removes daylight/dusk exposure and color shifts.
 denom=cv2.GaussianBlur(ok.astype('f4'),(0,0),30);mean=cv2.GaussianBlur(sm*ok,(0,0),30)/np.maximum(denom,1e-6)
 normalized=np.clip((sm-mean)/np.maximum(.04,mean),-.5,.5)
 return normalized,ok,sm
G,GM,_=prep(day);H,HM,_=prep(dusk);hh,ww=G.shape;vv,uu=np.where(GM);xz=np.c_[b[0]+(uu+.5)*step,b[1]+(vv+.5)*step]
# Keep geographically plausible reconstructed pavement interior. Most projected
# railing fragments are beyond x39. Use sparse evenly sampled grid.
sel=(xz[:,0]>16)&(xz[:,0]<38)&(xz[:,1]>90)&(xz[:,1]<124)&((uu%5)==0)&((vv%5)==0);pts=xz[sel];val=G[vv[sel],uu[sel]];assert len(pts)>200
# Disjoint longitudinal stripes for fitting vs checking, to avoid fitting every band.
train=(np.floor((pts[:,1]-90)/3).astype(int)%3)!=1;hold=~train
anchor=np.array([24.,120.])
def transform(p,pts):
 s,deg,dx,dz=p;v=np.deg2rad(deg);R=np.array([[np.cos(v),-np.sin(v)],[np.sin(v),np.cos(v)]]);return (pts-anchor)@R.T*s+anchor+np.array([dx,dz])
def score(p,sel):
 q=transform(p,pts[sel]);x=(q[:,0]-b[0])/step-.5;z=(q[:,1]-b[1])/step-.5;px=x.astype('f4')[:,None];pz=z.astype('f4')[:,None];dst=cv2.remap(H,px,pz,cv2.INTER_LINEAR).ravel();valid=cv2.remap(HM.astype('u1'),px,pz,cv2.INTER_NEAREST).ravel()>0
 v=val[sel][valid];w=dst[valid];support=valid.mean()
 if len(v)<150 or support<.35:return 2.,support,0.
 v=v-v.mean();w=w-w.mean();corr=(v*w).mean()/np.maximum(np.sqrt((v*v).mean()*(w*w).mean()),1e-6);return float(1-corr+.16*(1-support)),float(support),float(corr)
ranges=[(.27,.85),(-10,10),(-8,8),(-12,12)];alts=[]
for seed in [3,9,17,31]:
 fit=differential_evolution(lambda x:score(x,train)[0],ranges,maxiter=55,popsize=10,tol=.005,seed=seed,polish=False,workers=1)
 q=fit.x;alts.append({'parameters':q.tolist(),'fit':score(q,train),'withheldBands':score(q,hold)})
 print(alts[-1],flush=True)
alts.sort(key=lambda q:q['fit'][0]);best=alts[0]['parameters'];ident=[1.,0.,0.,0.];report={'best':alts[0],'alternatives':alts,'identityFit':score(ident,train),'identityWithheld':score(ident,hold),'trainSamples':int(train.sum()),'holdoutBandSamples':int(hold.sum()),'anchorM':anchor.tolist(),'limits':'Training versus held-out stripe bands, not independent source photo geometry. Repeated stripe pattern may be geographically ambiguous. Requires actual independent landmarks/holdout projection before selecting.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
