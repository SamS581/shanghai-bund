"""Shared west-side distant static seed survey from cross-supported training stereo.
No heldout depth or image colors used. This is a candidate, not a validated scan.
"""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def rays(w,h):
 u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,(np.arange(h,dtype=np.float32)+.5)/h);az=2*np.pi*u;el=(.5-v)*np.pi
 return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('originManifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--voxel',type=float,default=1.0);p.add_argument('--max-points',type=int,default=240000);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
 origin=np.array(json.load(open(a.originManifest))['worldOriginM']);records=[];colors=[];supports=[];indices=[]
 with zipfile.ZipFile(a.capture) as z:
  q=[r for r in json.load(z.open('poses.json'))['poses'] if r['role']=='train'];C=np.array([r['cameraLocalM'] for r in q]);tree=cKDTree(C[:,::2])
  for idx,r in enumerate(q):
   id=r['id'];d=np.load(io.BytesIO(z.read('depth/'+id+'.npz')));h,w=d['shape'];lab=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))));lab=cv2.resize(lab,(w,h),interpolation=cv2.INTER_NEAREST).ravel()
   sample=d['index'];dep=d['depth'];ag=d['agree'];ray=rays(w,h).reshape(-1,3)[sample]@np.array(r['rotationCameraToWorld'],np.float32).T;points=C[idx]+ray*dep[:,None];k=(ray[:,0]<-.25)&(lab[sample]==2)&(dep>95)&(dep<1400)&(ag>=2)&(points[:,1]>2.0)
   if not k.any():continue
   points=points[k];si=sample[k];ag=ag[k];dist=tree.query(points[:,::2],workers=2)[0];use=dist>95
   if not use.any():continue
   with Image.open(a.originals/(id+'.jpg')) as im:pix=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BOX)).reshape(-1,3)[si[use]]
   records.append(points[use]);colors.append(pix);supports.append(ag[use]);indices.append(np.full(use.sum(),idx,np.int32));print(id,int(use.sum()),flush=True)
 P=np.concatenate(records);c=np.concatenate(colors).astype(np.float32)/255;support=np.concatenate(supports);cams=np.concatenate(indices)
 key=np.floor(P/a.voxel).astype(np.int32);_,inv=np.unique(key,axis=0,return_inverse=True);n=np.bincount(inv)
 pair=inv.astype(np.int64)*len(q)+cams;uniq=np.unique(pair);multi=np.bincount(uniq//len(q),minlength=len(n))
 w=np.minimum(support,5).astype(np.float32);total=np.bincount(inv,weights=w);xyz=np.stack([np.bincount(inv,weights=P[:,i]*w)/total for i in range(3)],1)
 rgb=np.stack([np.bincount(inv,weights=c[:,i]*w)/total for i in range(3)],1)
 # Require independent camera centers and local geometric neighbors.
 ids=np.flatnonzero(multi>=2);xyz=xyz[ids];rgb=rgb[ids];count=multi[ids];assert len(xyz)>500
 dist,nb=cKDTree(xyz).query(xyz,k=6,workers=4);keep=dist[:,4]<7.;ix=np.flatnonzero(keep)
 if len(ix)>a.max_points:ix=np.random.default_rng(2026).choice(ix,a.max_points,replace=False,p=count[ix]/count[ix].sum())
 neighbors=xyz[nb[ix]]-xyz[ix,None];cov=np.einsum('nki,nkj->nij',neighbors,neighbors)/6;val,axes=np.linalg.eigh(cov);axes=axes[:,:,::-1].copy();axes[:,:,2]*=np.sign(np.linalg.det(axes))[:,None];scale=np.clip(np.sqrt(np.maximum(val[:,::-1],.04))*.8,.22,4.);quat=Rotation.from_matrix(axes).as_quat()[:,[3,0,1,2]]
 sh=np.zeros((len(ix),9,3),np.float32);sh[:,0]=(rgb[ix]-.5)/.28209479177387814
 np.savez_compressed(a.output/'initial.npz',means=(xyz[ix]-origin).astype(np.float32),scales=np.log(scale).astype(np.float32),quats=quat.astype(np.float32),opacities=np.full(len(ix),-.3,np.float32),sh=sh,step=np.array(0))
 rep={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; training stereo only','rawSupportedSamples':len(P),'uniqueVoxels':len(n),'multiCameraVoxels':len(ids),'selected':len(ix),'voxelM':a.voxel,'minimumDistanceToRouteM':95,'trainingCameras':len(q),'worldOriginM':origin.tolist(),'boundsXYZ':[xyz[ix].min(0).tolist(),xyz[ix].max(0).tolist()],'limits':'Far west label building, >=2 direct stereo reference support and >=2 source cameras per voxel, local neighbor pruning. Candidate only; may overlap historic facades and may contain erroneous distant geometry.'}
 (a.output/'manifest.json').write_text(json.dumps(rep,indent=2));print(rep)
if __name__=='__main__':main()
