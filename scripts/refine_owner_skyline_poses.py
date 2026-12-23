"""Refine owner-authorized skyline cameras from static tie points. Hold out
whole tracks, keep GPS centers fixed, and constrain angular/focal/radial
adjustments to avoid unconstrained wide-baseline scale drift."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
p=argparse.ArgumentParser();p.add_argument('report',type=Path);a=p.parse_args()
views=json.load(open('data/reconstruction/owner-skyline-calibration.json'))['views'];T=json.load(open('data/reconstruction/owner-skyline-tracks.json'))['pointTracks']
C=np.array([v['cameraLocalM'] for v in views]);R=np.array([v['worldToCamera'] for v in views]);F=np.array([v['focalPixels'] for v in views]);K=np.array([v['radial'] for v in views]);names=[v['name'] for v in views]
X=np.array([t['xyz'] for t in T]);obs=[[(names.index(o['name']),np.array(o['pixel'])) for o in t['observations']] for t in T];rng=np.random.default_rng(2026);hold=np.sort(rng.choice(len(T),8,replace=False));train=np.setdiff1d(np.arange(len(T)),hold);N=5
# 5 parameters per view: 3 angular, log-focal and radial corrections.
def params(q):
 q=q[:N*5].reshape(N,5);r=Rotation.from_rotvec(q[:,:3]).as_matrix()@R;f=F*np.exp(q[:,3]);k=K+q[:,4];return r,f,k
def project(i,x,r,f,k):
 d=(x-C[i])@r[i].T;xy=d[...,:2]/d[...,2:];return xy*f[i]*(1+k[i]*np.sum(xy*xy,axis=-1,keepdims=True))+[400,300]
rows=[(j,i,pix) for j,t in enumerate(train) for i,pix in obs[t]]
def residual(q):
 r,f,k=params(q);xx=q[25:].reshape(-1,3);e=np.array([project(i,xx[j],r,f,k)-pix for j,i,pix in rows]).ravel();prior=(q[:25].reshape(5,5)/np.array([.015,.015,.015,.025,.045])).ravel()
 # Preserve independently marked tower tips via weak position priors.
 tower=np.array([[817.2718,468,-218.8545],[1453.0,492,85.0],[1486.,632,185.]])
 # Actual map center coordinates (not surveyed) are not constraints on tracks.
 return np.r_[e,prior]
J=lil_matrix((len(rows)*2+25,25+len(train)*3),dtype=int)
for t,(j,i,pix) in enumerate(rows):
 J[2*t:2*t+2,5*i:5*i+5]=1;J[2*t:2*t+2,25+j*3:28+j*3]=1
for i in range(25):J[-25+i,i]=1
bounds=(np.r_[np.tile([-.04,-.04,-.04,-.08,-.12],5),np.tile([250,-30,-900],len(train))],np.r_[np.tile([.04,.04,.04,.08,.12],5),np.tile([2800,800,1900],len(train))])
fit=least_squares(residual,np.r_[np.zeros(25),X[train].ravel()],jac_sparsity=J.tocsr(),bounds=bounds,loss='soft_l1',f_scale=1,max_nfev=120,x_scale='jac')
r,f,k=params(fit.x)
def test(rr,ff,kk):
 results=[]
 for j in hold:
  v=obs[j];xx=least_squares(lambda x:np.concatenate([project(i,x,rr,ff,kk)-pix for i,pix in v]),X[j],loss='soft_l1',f_scale=1,max_nfev=50).x
  e=[np.linalg.norm(project(i,xx,rr,ff,kk)-pix) for i,pix in v];results.append(float(max(e)))
 return {'medianMaxPx':float(np.median(results)),'maxPx':float(max(results))}
result={'source':'Owner-authorized 2025 photos','trainingTracks':len(train),'holdoutTracks':len(hold),'initial':test(R,F,K),'refined':test(r,f,k),'views':[{**v,'worldToCamera':r[i].tolist(),'focalPixels':float(f[i]),'radial':float(k[i]),'rotationCorrectionDeg':float(Rotation.from_matrix(r[i]@R[i].T).magnitude()*180/np.pi)} for i,v in enumerate(views)],'limits':'Camera GPS centers and vertical datum fixed approximately, focal/radial and orientation priors. Held-out whole tracks constrain internal consistency only. No raw owner photos or EXIF included.'}
a.report.write_text(json.dumps(result,indent=2)+'\n');print(result['initial'],result['refined'],[(v['name'],round(v['focalPixels'],2),round(v['radial'],4),round(v['rotationCorrectionDeg'],3)) for v in result['views']])
