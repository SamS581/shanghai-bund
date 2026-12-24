"""Frozen whole-photo actual WebGL targets for the lower eastern facade patches.
Render the same perspective camera as real holdout crops; no refit."""
import json,ctypes
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);out=Path('east-qa-333');out.mkdir(exist_ok=True);D=np.load('east-facade-projection-332/model.npz');P=D['vertices'];F=np.ascontiguousarray(D['triangles'],'u4');RGB=np.ones_like(P,'f4')
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);S=256;rows=[]
for k in [5,15,25]:
 q=poses[k];assert q['role']=='holdout';C=np.array(q['cameraLocalM']);target=C+np.array([1000.,75.,0.]);fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);quat=Rotation.from_matrix(R).as_quat();fov=55.;f=S/2/np.tan(np.radians(fov/2));name=f'east-{k}'
 r={'label':name,'mode':'dusk','view':{'name':name,'cameraWorldM':C.tolist(),'quatWXYZ':quat[[3,0,1,2]].tolist()},'fov':fov};rows.append(r);(out/(name+'.json')).write_text(json.dumps([r]))
 yy,xx=np.mgrid[0:S,0:S].astype('f4');ray=np.stack([(xx+.5-S/2)/f,(yy+.5-S/2)/f,np.ones_like(xx)],-1)@R;Q=np.array(q['rotationCameraToWorld']);v=ray@Q;n=np.linalg.norm(v,axis=-1);lon=np.arctan2(v[...,0],-v[...,2])%(2*np.pi);lat=np.arcsin(np.clip(v[...,1]/n,-1,1))
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.asarray(im.convert('RGB'));W,H=im.size
 photo=cv2.remap(I,(lon*W/(2*np.pi)-.5).astype('f4'),((.5-lat/np.pi)*H-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);Image.fromarray(photo).save(out/(name+'-ref.png'))
 pc=(P-C)@R.T;z=pc[:,2];proj=np.ascontiguousarray(np.column_stack([pc[:,:2]/z[:,None]*f+S/2-.5,z]),'f4');dep=np.full((S,S),np.inf,'f4');img=np.zeros((S,S,3),'f4');lib.render_color(proj.ctypes.data,RGB.ctypes.data,F.ctypes.data,len(F),S,S,dep.ctypes.data,img.ctypes.data);mask=np.isfinite(dep);Image.fromarray(np.uint8(mask)*255).save(out/(name+'-mask.png'));Image.fromarray(cv2.dilate(np.uint8(mask)*255,np.ones((15,15),np.uint8))).save(out/(name+'-region.png'))
# Typical walkable eye viewpoint near midway, normal FOV, translated 1.5m.
q=poses[15];C=np.array(q['cameraLocalM']);C[0]+=1.5;tar=C+np.array([1000.,75.,0.]);fw=tar-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);quat=Rotation.from_matrix(R).as_quat();r={'label':'east-walk','mode':'dusk','view':{'name':'east-walk','cameraWorldM':C.tolist(),'quatWXYZ':quat[[3,0,1,2]].tolist()},'fov':75.};(out/'east-walk.json').write_text(json.dumps([r]))
(out/'cases.json').write_text(json.dumps(rows+[r],indent=2))
