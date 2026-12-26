"""Frozen camera candidates for active-scene visibility-aware foliage
infill. Use train-role source semantic green support only, separate
geometry-reserve split. The Blender audit will reject cells already
occluded by existing visible geometry. No whole-photo holdouts.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
p=Path('quality-pilot-387/route-native-canopy-1410');D=np.load(p/'route-corroborated-canopy-1410-private.npz');V=D['positions'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);N=len(V);K=4;L=2
fit=np.full((N,K),-1,'i2');fr=np.full((N,K),1e9,'f4');res=np.full((N,L),-1,'i2');rr=np.full((N,L),1e9,'f4')
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM']);d=V-C;r=d@np.asarray(q['rotationCameraToWorld']);dist=np.linalg.norm(r,axis=1);u=np.mod(np.arctan2(r[:,0],-r[:,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[:,1]/np.maximum(dist,1e-8),-1,1))/np.pi;M=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));h,w=M.shape;lab=M[np.clip((v*h).astype(int),0,h-1),(u*w).astype(int)%w];ok=(lab==8)&(dist>3)&(dist<44)&(abs(V[:,2]-C[2])<37);quality=dist/(.6+.4*np.clip(abs(d[:,0])/np.maximum(dist,.001),0,1));a,b=(res,rr) if i%4==1 else (fit,fr);ind=np.flatnonzero(ok&(quality<b[:,-1])); 
 if not len(ind):continue
 oldidx=a[ind].copy();old=b[ind].copy();cand=np.c_[old,quality[ind]];idx=np.c_[oldidx,np.full(len(ind),i,dtype='i2')];order=np.argsort(cand,axis=1)[:,:b.shape[1]];a[ind]=np.take_along_axis(idx,order,axis=1);b[ind]=np.take_along_axis(cand,order,axis=1)
np.savez_compressed(p/'visibility-camera-candidates-1433-private.npz',positions=V,fitCameraIndex=fit,geometryReserveCameraIndex=res,cameraCenters=np.asarray([q['cameraLocalM']for q in Q]))
valid=(fit>=0).sum(1)>=2;rv=(res>=0).sum(1)>=1
rep={'sourceCorroboratedCells':N,'cellsWithTwoFitGreenRays':int(valid.sum()),'cellsWithGeometryReserveGreenRay':int(rv.sum()),'cellsWithBoth':int((valid&rv).sum()),'maxFitRaysPerCell':K,'maxReserveRaysPerCell':L,'limits':'Source semantic ray evidence only; occlusion and actual active physical foliage visibility still require Blender scene raycast. No new geometry or scene selected.'};(p/'visibility-camera-candidates-1433-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
