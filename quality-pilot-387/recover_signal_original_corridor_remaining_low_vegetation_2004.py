"""Recover low landward vegetation evidence missed by earlier above-camera
crown filter. Source training depth samples only, multiview voxel support,
explicit inferred mound geometry later. No exact species or plant survey."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))]
G=[json.load(open(R/f'original-corridor-{r}-refined-deck-private.json'))for r in ('fourth','fifth','sixth')];V=np.concatenate([np.array(g['vertices']).reshape(-1,31,3)if j==0 else np.array(g['vertices']).reshape(-1,31,3)[1:]for j,g in enumerate(G)]);ss=np.concatenate([np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31) if j==0 else np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31)[1:]for j,g in enumerate(G)])
edge=V[:,-1];side=edge[:,:2]-V[:,0,:2];side/=np.linalg.norm(side,axis=1,keepdims=True);tree=cKDTree(edge[:,:2]);pts=[];row=[]
for j,q in enumerate(P):
 if q['role']!='train' or cs[j]<ss[0]-24 or cs[j]>ss[-1]+24:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];L=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));lh,lw=L.shape;sem=L[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 ok=(sup>=2)&(dep>2.5)&(dep<32)&(sem==8);theta=((xu[ok]+.5)/w-.5)*2*np.pi;e=(.5-(yu[ok]+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);W=(np.asarray(q['cameraLocalM'])+ray@np.asarray(q['rotationCameraToWorld']).T*dep[ok,None])@B.T
 dd,k=tree.query(W[:,:2]);lat=np.sum((W[:,:2]-edge[k,:2])*side[k],axis=1);height=W[:,2]-edge[k,2];good=(lat>-2.0)&(lat<11)&(height>-.4)&(height<3.6)&(dd<13)&(abs(ss[k]-cs[j])<28)
 pts.append(W[good]);row.append(np.full(good.sum(),j,np.int16))
a=np.concatenate(pts);rows=np.concatenate(row);step=.28;key=np.floor(a/step).astype(np.int32);K,ix=np.unique(key,axis=0,return_inverse=True);counts=np.bincount(ix);n=len(K);pairs=np.unique(np.c_[ix,rows],axis=0);nviews=np.bincount(pairs[:,0],minlength=n);mean=np.stack([np.bincount(ix,weights=a[:,k],minlength=n)/counts for k in range(3)],1);good=(counts>=3)&(nviews>=2)
Q=mean[good];_,k=tree.query(Q[:,:2]);lat=np.sum((Q[:,:2]-edge[k,:2])*side[k],axis=1);height=Q[:,2]-edge[k,2];np.savez_compressed(R/'original-corridor-remaining-low-vegetation-cells-private.npz',world=Q,station=ss[k],lateralFromEdgeM=lat,heightAboveDeckEdgeM=height,views=nviews[good],counts=counts[good])
report=dict(rawRecords=len(a),corroboratedCells=len(Q),medianViews=float(np.median(nviews[good])),voxelM=step,limits='Training-only low vegetation depth samples on landward edge corridor; unobserved stems, base profiles and species not measured.')
(R/'original-corridor-remaining-low-vegetation-metrics-private.json').write_text(json.dumps(report,indent=2));print(report)
