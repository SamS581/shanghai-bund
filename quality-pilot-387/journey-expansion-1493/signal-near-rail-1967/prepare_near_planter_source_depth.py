"""Training-only cross-supported vegetation depth on the actual low west planter.
Separate local shrub volume from mature canopy; no exact species or geometry claim."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion,map_coordinates
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3);S=np.linspace(D['stationStart'],D['stationEnd'],len(V));# dense exact centerline interpolation
st=np.linspace(S[0],S[-1],len(S)*8);Q=np.empty((len(st),31,3))
for i in range(31):
 for j in range(3):Q[:,i,j]=np.interp(st,S,V[:,i,j])
C=Q[:,15];side=Q[:,-1,:2]-Q[:,0,:2];side/=np.linalg.norm(side,axis=-1,keepdims=True);half=np.sum((Q[:,-1,:2]-C[:,:2])*side,axis=-1);tree=cKDTree(C[:,:2])
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
TRAIN=[i for i in range(80,97)if P[i]['role']=='train'];HOLD=[79,85,92,95,99];assert all(P[i]['role']=='holdout'for i in HOLD)
allPoints=[];allLocal=[];allRows=[];counts=[]
for i in TRAIN:
 q=P[i];D=np.load(io.BytesIO(Z.read(f"depth/{q['id']}.npz")));h,w=D['shape'];ix=D['index'];d=D['depth'];good=(D['agree']>=2)&np.isfinite(d)&(d>=2)&(d<=24);ix=ix[good];d=d[good];yy=ix//w;xx=ix%w;u=(xx+.5)/w;v=(yy+.5)/h
 lab=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{q['id']}-labels.png"))));H,W=lab.shape;m=binary_erosion(lab==8,iterations=2);g=map_coordinates(m.astype(np.uint8),[v*H-.5,u*W-.5],order=0,mode='wrap')>0;u=u[g];v=v[g];dep=d[g]
 a=(u-.5)*2*np.pi;e=(.5-v)*np.pi;ray=np.stack([-np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],-1)@np.asarray(q['rotationCameraToWorld']).T@B.T;o=B@np.asarray(q['cameraLocalM']);p=o+ray*dep[:,None];_,k=tree.query(p[:,:2]);cross=np.sum((p[:,:2]-C[k,:2])*side[k],axis=1)-half[k];z=p[:,2]-Q[k,-1,2];coords=np.c_[st[k],cross,z]
 near=(coords[:,0]>257)&(coords[:,0]<285)&(coords[:,1]>-.8)&(coords[:,1]<5)&(coords[:,2]>-.5)&(coords[:,2]<2.5);p=p[near];coords=coords[near];allPoints.append(p);allLocal.append(coords);allRows.append(np.full(len(p),i));counts.append(dict(row=i,depthVegetationNear=len(p)));print(i,len(p),flush=True)
P0=np.concatenate(allPoints);L=np.concatenate(allLocal);rows=np.concatenate(allRows);idx=np.floor(L/.10).astype(int);keys,inv=np.unique(idx,axis=0,return_inverse=True);frames=np.zeros(len(keys),int);num=np.bincount(inv,minlength=len(keys));forbidden=[]
for i in np.unique(rows):frames[np.unique(inv[rows==i])]+=1
cent=np.column_stack([np.bincount(inv,weights=P0[:,j],minlength=len(keys))/num for j in range(3)]);local=np.column_stack([np.bincount(inv,weights=L[:,j],minlength=len(keys))/num for j in range(3)]);ok=frames>=2
np.savez_compressed('CP1373-planter-train-depth-voxels-private.npz',world=cent[ok],local=local[ok],frames=frames[ok],samples=num[ok],rawWorld=P0,rawLocal=L,rawRows=rows)
out=dict(trainingRows=TRAIN,heldRows=HOLD,depthVegetationNear=len(P0),voxelM=.1,totalVoxels=len(keys),twoFrameVoxels=int(ok.sum()),threeFrameVoxels=int((frames>=3).sum()),counts=counts,localCrossBeyondDeckPercentiles=np.quantile(local[ok,1],[.1,.25,.5,.75,.9]).tolist(),localHeightRelativeDeckPercentiles=np.quantile(local[ok,2],[.1,.25,.5,.75,.9]).tolist(),limits='Source-labeled cross-supported depth for low west planting zone; vegetation movement/occlusion and root/ground contact not established. No geometry or source texture candidate.')
Path('CP1373-planter-train-depth-audit-private.json').write_text(json.dumps(out,indent=2));print(out)
