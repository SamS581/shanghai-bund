"""Warm start a high-capacity far field on native silhouette v4 observations.
All training camera roles frozen. Add only measured cross-supported distant
East points from stereo, with multi-source voxel consensus. Holdouts untouched."""
import json,numpy as np,cv2,struct,shutil
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
root=Path('far-native-v4');ds=root/'train';(ds/'images').mkdir(parents=True,exist_ok=True);(ds/'sparse/0').mkdir(parents=True,exist_ok=True)
m=json.load(open('east-silhouette-v4/east-photo-manifest.json'));origin=np.array(m['origin']);poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']};S=1536;F=S*m['sources'][0]['intrinsicsNormalized'][0];rows=[]
for q in m['sources']:
 id=q['id'];assert poses[id]['role']=='train';rgba=np.array(Image.open('east-silhouette-v4/'+q['colorFile']).convert('RGBA'));a=rgba[:,:,3]>128
 rgba[:,:,:3]=np.where(a[...,None],rgba[:,:,:3],0);name=f'{id}.png';Image.fromarray(rgba).save(ds/'images'/name,compress_level=2)
 r=Rotation.from_matrix(np.asarray(q['rotationWorldToCamera'])).as_quat();quat=r[[3,0,1,2]]
 rows.append({'name':name,'photoId':id,'role':'train','cameraWorldM':q['cameraWorldM'],'quatWXYZ':quat.tolist(),'translation':q['translationLocal'],'opaquePixels':int(a.sum())})
# Standard COLMAP PINHOLE model. Camera poses/translation use same global scene origin.
with (ds/'sparse/0/cameras.bin').open('wb') as f:f.write(struct.pack('<QiiQQ4d',1,1,1,S,S,F,F,S/2-.5,S/2-.5))
with (ds/'sparse/0/images.bin').open('wb') as f:
 f.write(struct.pack('<Q',len(rows)))
 for i,r in enumerate(rows):f.write(struct.pack('<i7di',i+1,*r['quatWXYZ'],*r['translation'],1));f.write(r['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
# Reuse old globally anchored 269k Gaussian field, without reconstructing private imagery.
prior=root/'prior.npz';import_ply('release230/Full-scene/shared-far.ply',prior);a=np.load(prior);keys=['means','scales','quats','opacities','sh'];data={k:a[k].copy() for k in keys}
# Find actual independently corroborated distant stereo: high distance, east
# direction, building semantic label, multiple depth-map agreement.
def sample(p):
 id=p['id'];C=np.array(p['cameraLocalM']);Q=np.array(p['rotationCameraToWorld']);d=np.load('capture/depth/'+id+'.npz');h,w=d['shape'];ix=d['index'];depth=d['depth'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi
 r=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1);v=r@Q.T;P=C+v*depth[:,None];lab=np.array(Image.open('capture/train/'+id+'-labels.png').resize((w,h),Image.Resampling.NEAREST)).ravel()[ix]
 ok=(d['agree']>=2)&(depth>200)&(depth<2300)&(v[:,0]>.4)&(P[:,1]>-1)&(lab==2)&(P[:,0]>180)
 if not ok.any():return None
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));uu=np.int32(np.clip((ix[ok]%w+.5)/w*im.shape[1],0,im.shape[1]-1));vv=np.int32(np.clip((ix[ok]//w+.5)/h*im.shape[0],0,im.shape[0]-1));rgb=im[vv,uu]
 return P[ok]-origin,rgb,np.full(ok.sum(),int(list(poses).index(id)),np.int16)
with ThreadPoolExecutor(max_workers=2) as pool:pts=[r for r in pool.map(sample,[p for p in poses.values() if p['role']=='train']) if r is not None]
if pts:
 P=np.concatenate([r[0] for r in pts]);rgb=np.concatenate([r[1] for r in pts]);ids=np.concatenate([r[2] for r in pts]);keysV=np.floor(P/1.6).astype(int);uniq,inv=np.unique(keysV,axis=0,return_inverse=True);n=len(uniq);counts=np.bincount(inv)
 # Distinct training-camera support in shared voxel.
 pairs=np.unique(np.column_stack([inv,ids]),axis=0);support=np.bincount(pairs[:,0],minlength=n);xyz=np.column_stack([np.bincount(inv,weights=P[:,i],minlength=n)/counts for i in range(3)]);col=np.column_stack([np.bincount(inv,weights=rgb[:,i],minlength=n)/counts/255 for i in range(3)])
 near=cKDTree(data['means']).query(xyz,workers=4)[0];keep=(support>=2)&(near>.8)&(near<35);xyz=xyz[keep];col=col[keep];sup=support[keep]
 if len(xyz)>100000:
  sel=np.argsort(-sup)[:100000];xyz,col=xyz[sel],col[sel]
 nnew=len(xyz);sh=np.zeros((nnew,9,3),np.float32);sh[:,0,:]=(col-.5)/.28209479177387814;quats=np.zeros((nnew,4),np.float32);quats[:,0]=1;add={'means':xyz.astype(np.float32),'scales':np.full((nnew,3),np.log(.9),np.float32),'quats':quats,'opacities':np.full(nnew,-1.5,np.float32),'sh':sh};data={k:np.concatenate([data[k],add[k]]) for k in keys}
else:P=[];nnew=0
np.savez_compressed(root/'init.npz',**data,step=np.array(0));export_ply(root/'init.npz',ds/'init.ply')
manifest={'source':m['source'],'worldOriginM':origin.tolist(),'size':S,'fovDegrees':80,'trainingViews':len(rows),'trainingPanoramas':len(rows),'views':rows,'initialGaussians':len(a['means']),'addedStereoSeeds':nnew,'candidateRawStereoSamples':len(P),'limits':'V4 masks retain source-only detail but have unknown occlusion and possible sky errors; embedded alpha treats unobserved as transparent. All source photos are training role, no holdout colors or poses used.'};json.dump(manifest,open(root/'manifest.json','w'),indent=2);print({k:v for k,v in manifest.items() if k!='views'},flush=True)
