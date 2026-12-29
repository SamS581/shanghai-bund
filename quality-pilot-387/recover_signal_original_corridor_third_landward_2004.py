"""Recover training-only cross-supported depth along landward edge of
regional original-capture pilot. Semantic vegetation and masonry observations
are surface evidence, not automatically a hedge or bench model."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.asarray([q['cameraLocalM']for q in P])[:,[0,2,1]]*[1,-1,1];st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));center=V[:,15,:];land=V[:,-1,:];tree=cKDTree(center[:,:2]);side=land-center;side[:,2]=0.;side/=np.linalg.norm(side,axis=1)[:,None];A=[];K=[];U=[];Y=[];H=[];F=[]
for j,q in enumerate(P):
 if q['role']!='train' or not ss[0]-22<=st[j]<=ss[-1]+22:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];label=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));lh,lw=label.shape;sem=label[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 theta=((xu+.5)/w-.5)*2*np.pi;e=(.5-(yu+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);world=np.asarray(q['cameraLocalM'])+(ray@np.asarray(q['rotationCameraToWorld']).T)*dep[:,None];ok=(sup>=2)&(dep<39)&(dep>2.0)&np.isin(sem,(0,1,2,3,4,5,8,9,255))
 W=world[ok][:,[0,2,1]]*[1,-1,1];zy=sem[ok];_,i=tree.query(W[:,:2]);offset=np.sum((W[:,:2]-land[i,:2])*side[i,:2],axis=1);height=W[:,2]-land[i,2];good=(offset>-4)&(offset<15)&(height>-4)&(height<14)&(ss[i]>ss[0]+.5)&(ss[i]<ss[-1]-.5)
 A.append(W[good]);K.append(zy[good]);U.append(ss[i[good]]);Y.append(offset[good]);H.append(height[good]);F.append(np.full(good.sum(),j,np.int16))
a=np.concatenate(A);k=np.concatenate(K);s=np.concatenate(U);y=np.concatenate(Y);h=np.concatenate(H);f=np.concatenate(F)
np.savez_compressed(R/'original-corridor-third-landward-source-points-private.npz',world=a,label=k,station=s,lateralFromDeckEdge=y,heightFromDeckEdge=h,view=f)
print('points',len(a),'classes',[(int(q),int((k==q).sum())) for q in np.unique(k)],flush=True)
for label in (2,3,4,5,8,9):
 m=k==label;print(label,'count',int(m.sum()),'x,y range',np.round(np.percentile(y[m],[10,25,50,75,90]),2).tolist(),np.round(np.percentile(h[m],[10,25,50,75,90]),2).tolist() if np.any(m) else [],flush=True) if np.any(m) else None
# Render 2D plan and elevation counts of vegetation evidence.
color=(k==8);rec=[]
for lo in np.arange(ss[0],ss[-1],5):
 m=color&(s>=lo)&(s<lo+5)&(h>0)&(h<2.5)&(y>-2)&(y<7)
 if m.sum()>10:rec.append(dict(start=float(lo),count=int(m.sum()),views=len(set(f[m].tolist())),offsetQ=np.percentile(y[m],[10,25,50,75,90]).tolist(),heightQ=np.percentile(h[m],[10,25,50,75,90]).tolist()))
(R/'original-corridor-third-landward-low-veg-summary-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
