"""Recover corroborated mature vegetation crown evidence along the still
unfinished continuation of the original 490m route. Training-only depth and
semantic labels, with path-relative landward and height bounds. No ground or
tree source labels from the wholly withheld panoramas."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.asarray([q['cameraLocalM']for q in P])@B.T;ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];T=np.roll(C,-3,axis=0)-np.roll(C,3,axis=0);T[:3]=C[3]-C[0];T[-3:]=C[-1]-C[-4];T=T[:,:2];T/=np.linalg.norm(T,axis=1)[:,None].clip(1e-8);U=np.stack([-T[:,1],T[:,0]],1);kdt=cKDTree(C[:,:2]);allpts=[];allrows=[]
# Use overlapping source cameras in training-only capture network.
for j,q in enumerate(P):
 if q['role']!='train' or ss[j]<226 or ss[j]>ss[-1]+1:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];L=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));lh,lw=L.shape;sem=L[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 ok=(sup>=2)&(dep>3)&(dep<49)&(sem==8);theta=((xu[ok]+.5)/w-.5)*2*np.pi;e=(.5-(yu[ok]+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);W=(np.asarray(q['cameraLocalM'])+ray@np.asarray(q['rotationCameraToWorld']).T*dep[ok,None])@B.T;dist,i=kdt.query(W[:,:2]);off=np.sum((W[:,:2]-C[i,:2])*U[i],axis=1);z=W[:,2]-C[i,2];good=(ss[i]>246)&(off>5.0)&(off<30.)&(z>.35)&(z<13.8)
 allpts.append(W[good]);allrows.append(np.full(good.sum(),j,np.int16));print(j,int(good.sum()),flush=True)
a=np.concatenate(allpts);rows=np.concatenate(allrows);step=.36;key=np.floor(a/step).astype(np.int32);K,ix=np.unique(key,axis=0,return_inverse=True);counts=np.bincount(ix);n=len(K);pairs=np.unique(np.c_[ix,rows],axis=0);nviews=np.bincount(pairs[:,0],minlength=n);mean=np.stack([np.bincount(ix,weights=a[:,k],minlength=n)/counts for k in range(3)],1);good=(counts>=4)&(nviews>=2)
V=mean[good];_,i=kdt.query(V[:,:2]);off=np.sum((V[:,:2]-C[i,:2])*U[i],axis=1);z=V[:,2]-C[i,2];np.savez_compressed(R/'original-corridor-future-canopy-corroborated-private.npz',world=V,station=ss[i],lateral=off,heightAboveSourceCamera=z,views=nviews[good],counts=counts[good]);report=dict(rawRecords=len(a),corroboratedCells=len(V),medianViews=float(np.median(nviews[good])),stationRange=[float(ss[i].min()),float(ss[i].max())],voxelM=step,limits='Source depth-correlated vegetation cells only; individual branches, exact species and roots not measured. Continuation scenery, not new walkable reconstruction.')
(R/'original-corridor-future-canopy-metrics-private.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
