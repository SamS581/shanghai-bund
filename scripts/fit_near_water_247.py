"""Fit actual near-water color as a function of viewing geometry using training
panoramas only. A measured tile still supplies ripple detail; heldouts compare
same rays with old shader fallback. Not a physically surveyed wave simulation."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
cv2.setNumThreads(1)
m=json.load(open('accepted238-manifest.json'));p=json.load(open('capture/poses.json'))['poses'];path=np.array(m['splat']['routePointsM']);tile=np.asarray(Image.open('release230/Full-scene/'+m['environment']['waterTileFile']).convert('RGB'),np.float32)/255
H,W=512,1024;yy,xx=np.meshgrid((np.arange(H)+.5)/H,(np.arange(W)+.5)/W,indexing='ij');az=xx*2*np.pi;el=(.5-yy)*np.pi;local=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def sample(q):
 id=q['id'];role=q['role'];C=np.array(q['cameraLocalM']);r=local@np.array(q['rotationCameraToWorld']).T;dist=(-5.6-C[1])/np.minimum(r[...,1],-1e-6);P=C+dist[...,None]*r;horizontal=np.linalg.norm(P[...,::2]-C[::2],axis=-1);xEdge=11.8+(P[...,2]+63.9)*.045
 # The nearest river margin is ambiguous. Prefer at least 10 m east of
 # the actual pedestrian capture center and above 14 m horizontal distance.
 lab=np.asarray(Image.open('capture/'+role+'/'+id+'-labels.png').resize((W,H),Image.Resampling.NEAREST));dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8));ok=(r[...,0]>.48)&(r[...,1]<-.07)&(horizontal>15)&(horizontal<85)&(P[...,0]>np.interp(P[...,2],path[:,2],path[:,0])+12)&np.isin(lab,[0,1,9,255])&(dyn==0)
 im=np.asarray(Image.open('capture/'+role+'/'+id+'-rgb.webp').resize((W,H),Image.Resampling.BOX),np.float32)/255
 # Coordinates based on actual world ray not image position.
 n=-r[...,1];v=r[...,2];z=np.clip((C[2]-40)/260,-1,1);X=np.stack([np.ones_like(n),n,n*n,v,v*v,n*v,np.ones_like(n)*z,n*z],-1)
 u=((P[...,0]/6.5)%1*tile.shape[1]-.5).astype(np.float32);w=((P[...,2]/6.5)%1*tile.shape[0]-.5).astype(np.float32);rip=cv2.remap(tile,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 return X[ok],im[ok],rip[ok],horizontal[ok]
Xs=[];Ys=[];Bs=[];Ds=[]
for q in [q for q in p if q['role']=='train']:
 x,y,b,d=sample(q);Xs.append(x[::5]);Ys.append(y[::5]);Bs.append(b[::5]);Ds.append(d[::5])
X=np.concatenate(Xs);Y=np.concatenate(Ys);B=np.concatenate(Bs);D=np.concatenate(Ds)
# Robust fit to source color, anchor high-frequency ripple residual with
# conservative retained texture amplitude; test before adopting actual shader.
coef=np.column_stack([least_squares(lambda c: X@c-Y[:,j],np.linalg.lstsq(X,Y[:,j],rcond=None)[0],loss='soft_l1',f_scale=.04).x for j in range(3)])
med=tile.mean((0,1));rows=[]
for q in [q for q in p if q['role']=='holdout']:
 x,y,b,d=sample(q)
 if len(x)<100:continue
 pred=np.clip(x@coef+(b-med)*.65,0,1);mask=d<65
 if mask.sum()<100:continue
 rows.append({'id':q['id'],'eligible':int(mask.sum()),'baselineMAE':float(abs(b-y)[mask].mean()),'fitMAE':float(abs(pred-y)[mask].mean())})
r={'source':'Training-only original capture water rays, semantic and geometric eligibility','features':['1','incidence','incidenceSquared','directionZ','directionZSquared','incidenceDirectionZ','routeZ','incidenceRouteZ'],'coefficients':coef.tolist(),'tileMeanRGB':med.tolist(),'trainingSamples':len(X),'holdout':rows,'limits':'Approximate plane and semantic water; fit only low-frequency near-water color. Actual water motion is not measured.'}
json.dump(r,open('near-water-fit-247.json','w'),indent=2);print('train',len(X),'holdout',len(rows),'mean',np.mean([q['baselineMAE'] for q in rows]),np.mean([q['fitMAE'] for q in rows]),'improved',sum(q['fitMAE']<q['baselineMAE'] for q in rows),flush=True)
