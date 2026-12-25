"""Longitudinal multi-view static west architecture feature tracks from the
original calibrated capture. Building-only semantic masks, known camera
epipolar geometry and at least three camera views per reconstructed point;
no whole-photo holdouts. This probes actual shape where generic context
planes failed the strict 970 depth gate."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.optimize import least_squares
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'west-long-baseline-971';d.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
stations=np.r_[np.linspace(5,100,9),np.linspace(155,287,12)]
keys=[]
for z in stations:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
 if q['id'] not in [t['id'] for t in keys]:keys.append(q)
W,H=1600,960;f=W/(2*np.tan(np.deg2rad(49)));up=np.deg2rad(11);fw=np.array([-np.cos(up),np.sin(up),0]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);yy,xx=np.mgrid[:H,:W];r=np.stack(((xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)),axis=-1);r=r@R;r/=np.linalg.norm(r,axis=-1,keepdims=True)
sift=cv2.SIFT_create(nfeatures=3700,contrastThreshold=.012,edgeThreshold=14);C=[];P=[];DESC=[];RAY=[]
for i,q in enumerate(keys):
 a=r@np.array(q['rotationCameraToWorld']);lon=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 sid=q['id'];im=np.asarray(Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2]
 crop=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape
 mask=cv2.remap((lab==2).astype('u1')*255,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask=cv2.erode(mask,np.ones((7,7),'u1'))
 kp,z=sift.detectAndCompute(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),mask);uv=np.array([a.pt for a in kp],dtype='f4');ray=np.c_[(uv+.5-[W/2,H/2])/f,np.ones(len(uv))]@R;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
 C.append(np.array(q['cameraLocalM']));P.append(uv);DESC.append(z);RAY.append(ray);print('features',i,round(C[-1][2],1),len(uv),flush=True)
 # A small source-only overview enables later geometric inspection.
 if i in [0,4,8,9,14,20]:Image.fromarray(crop).resize((800,480)).save(d/f'train-{i}-private.jpg',quality=90)
C=np.array(C);matcher=cv2.BFMatcher();edges=[];pairs=[]
for i in range(len(keys)):
 for j in range(i+1,min(i+5,len(keys))):
  delta=C[j]-C[i];B=np.linalg.norm(delta)
  if B<5 or B>48:continue
  a=matcher.knnMatch(DESC[i],DESC[j],k=2);b=matcher.knnMatch(DESC[j],DESC[i],k=2)
  backwards={m.queryIdx:m.trainIdx for m,n in b if m.distance<.81*n.distance}
  count=0
  for m,n in a:
   if m.distance>.79*n.distance or backwards.get(m.trainIdx)!=m.queryIdx:continue
   r1,r2=RAY[i][m.queryIdx],RAY[j][m.trainIdx];p0=np.cross(delta,r1);norm=np.linalg.norm(p0)
   if norm<.1 or abs(r2@p0/norm)>.0025:continue
   dot=r1@r2;den=1-dot*dot
   if den<2e-5:continue
   s=(delta@r1-dot*(delta@r2))/den;t=(dot*(delta@r1)-delta@r2)/den
   if not (5<s<650 and 5<t<650):continue
   pa=C[i]+s*r1;pb=C[j]+t*r2;miss=np.linalg.norm(pa-pb)
   if miss>max(.9,.012*s):continue
   # Sort reliable descriptor ratio and 3D ray miss.
   score=m.distance/max(n.distance,1e-4)+miss/max(1.,.01*s)
   edges.append((score,(i,m.queryIdx),(j,m.trainIdx)));count+=1
  pairs.append([i,j,count])
print('edges',len(edges),flush=True)
# Union feature tracks, reject merges with duplicate different observations
# of the same camera. Track components must retain >=3 independent positions.
parent={};obs={}
def find(x):
 if x not in parent:parent[x]=x;obs[x]={x[0]:x[1]}
 if parent[x]!=x:parent[x]=find(parent[x])
 return parent[x]
for score,a,b in sorted(edges):
 x,y=find(a),find(b)
 if x==y:continue
 if set(obs[x])&set(obs[y]):continue
 if len(obs[x])<len(obs[y]):x,y=y,x
 parent[y]=x;obs[x].update(obs.pop(y))
out=[];quality=[]
for tr in obs.values():
 if len(tr)<3:continue
 idx=list(tr);r=np.array([RAY[i][tr[i]] for i in idx]);cent=C[idx];Q=np.eye(3)-r[:,:,None]*r[:,None,:];X=np.linalg.lstsq(Q.sum(0),np.einsum('nij,nj->i',Q,cent),rcond=None)[0]
 def residual(x):
  w=(x-cent)@R.T;uv=w[:,:2]/w[:,2:]*f+[W/2-.5,H/2-.5]
  return (uv-np.array([P[i][tr[i]] for i in idx])).ravel()
 if np.max(np.abs(residual(X)))>12:continue
 X=least_squares(residual,X,loss='soft_l1',f_scale=1.2,max_nfev=25).x;err=np.linalg.norm(residual(X).reshape(-1,2),axis=1);span=np.ptp(C[idx,2])
 if np.median(err)>1.7 or np.max(err)>4.5 or span<10 or X[0]>-8 or X[1]<4 or X[1]>250:continue
 out.append(X);quality.append([len(tr),span,np.median(err)])
out=np.array(out);quality=np.array(quality);np.savez_compressed(d/'static-west-tracks-private.npz',positions=out,quality=quality)
rep={'trainingCameras':len(keys),'candidatePairMatches':len(edges),'tracksAtLeast3Views':len(out),'medianBaselineM':float(np.median(quality[:,1])) if len(quality) else None,'medianReprojectionPx':float(np.median(quality[:,2])) if len(quality) else None,'limits':'Static semantic building SIFT tracks, relative calibration and multi-view consistency; no whole-photo holdout colors. Not dense complete mesh or proof of exact facade material.'}
(d/'west-tracks-971-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
# map actual reconstructed points and modeled context footprints
if len(out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(10,6))
 world=json.load(open(p/'west-context-959-faces-private.json'))
 for ob in world:
  v=np.asarray(ob['verticesWorldM']);x,z=v[:,0],v[:,2]
  if x.max()<-900 or z.max()<-50 or z.min()>370:continue
  ax.plot([x.min(),x.max(),x.max(),x.min(),x.min()],[z.min(),z.min(),z.max(),z.max(),z.min()],color='#aaaaaa',lw=.35)
 sc=ax.scatter(out[:,0],out[:,2],c=out[:,1],s=4,cmap='viridis',vmin=5,vmax=100);ax.scatter(C[:,0],C[:,2],s=12,c='red',label='Training positions');ax.set_xlim(-650,105);ax.set_ylim(-65,400);ax.set_aspect('equal');ax.set_xlabel('world east-west m');ax.set_ylabel('route axis m');ax.legend();fig.colorbar(sc,label='height m');fig.tight_layout();fig.savefig(d/'tracked-world-private.jpg',dpi=140)
