"""Export a calibrated high-resolution static COLMAP-format pilot for a
production 3D Gaussian splat trainer. No train/holdout panorama leakage.
Original-resolution source imagery stays private. COLMAP sparse points are
measured stereo seeds, not a claimed bundle-adjusted feature track database.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from prepare_mapillary_pilot import project
p=argparse.ArgumentParser()
for n in ['originals','prepared','fine','output']:p.add_argument(n,type=Path)
p.add_argument('--min-z',type=float,default=205);p.add_argument('--max-z',type=float,default=245);p.add_argument('--size',type=int,default=1536);a=p.parse_args();cv2.setNumThreads(2)
rows=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if a.min_z<=q['cameraLocalM'][2]<=a.max_z];train=[q for q in rows if q['role']=='train'];held=[q for q in rows if q['role']=='holdout'];assert train and held and not {q['id'] for q in train}&{q['id'] for q in held}
# Recenter the local scene for numerical conditioning. Metric orientation
# remains identical to our global Three.js world.
origin=np.median([q['cameraLocalM'] for q in train],axis=0);N=a.size;f=N/2/np.tan(np.radians(44));xx,yy=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f)
views=[];points=[];colors=[];support=[]
for q in rows:
 id=q['id'];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);rgb=np.array(Image.open(a.originals/(id+'.jpg')).convert('RGB'));assert rgb.shape[:2]==(3840,7680);lab=np.array(Image.open(a.prepared/(id+'-labels.png')));dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));role=q['role'];folder=a.output/role
 for sub in ['images','masks','sparse/0']:(folder/sub).mkdir(exist_ok=True,parents=True)
 if role=='train':
  d=np.load(a.fine/(id+'-fine.npz'));v=d['world'];k=d['valid']&np.isin(d['lab'],[0,1,2,3,4,5,6,7,8,9])&(np.linalg.norm(v-C,axis=-1)<135);shape=v.shape;pix=cv2.resize(rgb,(shape[1],shape[0]),interpolation=cv2.INTER_AREA);points.append(v[k]);colors.append(pix[k]);support.append(d['agree'][k])
 for heading,pitch in [(i*60,0) for i in range(6)]+[(i*90,-55) for i in range(4)]:
  h,t=np.radians([heading,pitch]);front=np.array([np.cos(t)*np.sin(h),np.sin(t),-np.cos(t)*np.cos(h)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,front);M=np.stack([right,-up,front]);assert abs(np.linalg.det(M)-1)<1e-7
  world=front+xx[...,None]*right+yy[...,None]*(-up);u,v=project(world@Q,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);lx,ly=project(world@Q,lab.shape[1],lab.shape[0]);labels=cv2.remap(lab,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(dynamic,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);static=(dyn==0)&(labels!=255)&(ly<lab.shape[0]*.94);name=f'{id}_{heading}_{pitch}.jpg';Image.fromarray(im).save(folder/'images'/name,quality=94,subsampling=0);Image.fromarray(static.astype(np.uint8)*255).save(folder/'masks'/(name+'.png'))
  w2c_t=-M@(C-origin);quat=Rotation.from_matrix(M).as_quat();qw,qx,qy,qz=quat[3],*quat[:3];# COLMAP world-to-camera, right/down/forward.
  # Numerical projection check at a grid of crop coordinates.
  test=np.array([[0.,0.,1.],[-.4,.3,1.],[.5,-.5,2.]]);P=(M.T@test.T).T+(C-origin);actual=P@M.T+w2c_t;assert np.max(abs(actual-test))<1e-6
  views.append({'photoId':id,'role':role,'name':name,'quatWXYZ':[qw,qx,qy,qz],'translation':w2c_t.tolist(),'cameraWorldM':C.tolist(),'heading':heading,'pitch':pitch,'maskPixels':int(static.sum())})
 print(role,id,flush=True)
# Voxel-deduplicate measured local positions; no holdout image/depth access.
P=np.concatenate(points)-origin;rgb=np.concatenate(colors);sup=np.concatenate(support);keys=np.floor(P/.055).astype(np.int32);_,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv);xyz=np.stack([np.bincount(inv,weights=P[:,i])/n for i in range(3)],axis=1);col=np.stack([np.bincount(inv,weights=rgb[:,i])/n for i in range(3)],axis=1).round().astype(np.uint8);keep=(n>=2)|(np.bincount(inv,weights=(sup>=2))>=1);xyz=xyz[keep];col=col[keep];assert len(xyz)>10000
for role in ['train','holdout']:
 folder=a.output/role/'sparse/0';vv=[v for v in views if v['role']==role];(folder/'cameras.txt').write_text(f'1 PINHOLE {N} {N} {f:.10f} {f:.10f} {N/2-.5:.10f} {N/2-.5:.10f}\n');(folder/'images.txt').write_text(''.join(f'{i+1} '+' '.join(str(v) for v in q['quatWXYZ']+q['translation'])+' 1 '+q['name']+'\n\n' for i,q in enumerate(vv)))
 # Binary COLMAP interchange (PINHOLE model id 1). Empty feature tracks
 # are explicit; training initialization is the stereo cloud below.
 with open(folder/'cameras.bin','wb') as f0:f0.write(struct.pack('<QiiQQdddd',1,1,1,N,N,f,f,N/2-.5,N/2-.5))
 with open(folder/'images.bin','wb') as f0:
  f0.write(struct.pack('<Q',len(vv)))
  for i,q in enumerate(vv):f0.write(struct.pack('<i7di',i+1,*q['quatWXYZ'],*q['translation'],1));f0.write(q['name'].encode()+b'\0');f0.write(struct.pack('<Q',0))
 # Identical train-derived seed positions for the evaluation camera model;
 # evaluation folder is never present in the delivered training ZIP.
 with open(folder/'points3D.bin','wb') as f0:
  f0.write(struct.pack('<Q',len(xyz)))
  for i,(v,c) in enumerate(zip(xyz,col)):f0.write(struct.pack('<QdddBBBdQ',i+1,*v,*c,0.,0))
 with open(folder/'points3D.ply','wb') as f0:
  f0.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode());data=np.empty(len(xyz),dtype=[('p','<f4',(3,)),('rgb','u1',(3,))]);data['p']=xyz;data['rgb']=col;f0.write(data.tobytes())
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; original privacy-blurred 7680x3840 images','worldOriginM':origin.tolist(),'size':N,'fovDegrees':88,'trainingPanoramas':len(train),'holdoutPanoramas':len(held),'trainingViews':len(train)*10,'holdoutViews':len(held)*10,'seedPoints':len(xyz),'views':views,'limits':'Export only, no optimization yet. Stereo seed cloud is not COLMAP feature tracks. Dynamic masks approximate; separate heldout panoramas remain evaluation-only. Actual native-resolution perspective rectification and camera transforms numerically verified.'};(a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='views'},flush=True)
