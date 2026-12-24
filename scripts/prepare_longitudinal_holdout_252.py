"""Freeze independent actual north/south browser benchmark from whole-photo
holdouts; fixed source building mask and training seed-supported subset."""
import json,math,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from reconstruct_longitudinal_stereo_252 import basis,project
cv2.setNumThreads(1)
root=Path('longitudinal-native-252');out=Path('longitudinal-qa-252');out.mkdir(exist_ok=True)
m=json.load(open(root/'manifest.json'));O=np.array(m['worldOriginM']);P=np.load(root/'initial.npz')['means']+O
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];assert len(poses)==28
# Eight spatially distributed whole-photo holdouts, fixed without considering scores.
inds=np.rint(np.linspace(0,len(poses)-1,8)).astype(int);S=512;F=650*S/768;X,Y=np.meshgrid((np.arange(S,dtype=np.float32)+.5-S/2)/F,(np.arange(S,dtype=np.float32)+.5-S/2)/F);rows=[]
for heading in [0,180]:
 M,_=basis(heading);rays=M[2]+X[...,None]*M[0]+Y[...,None]*M[1];B=P[P[:,2]<-235] if heading==0 else P[P[:,2]>325]
 for idx in inds:
  p=poses[idx];C=np.array(p['cameraLocalM']);Q=np.asarray(p['rotationCameraToWorld'],np.float32);lab=np.asarray(Image.open(Path('capture/holdout')/(p['id']+'-labels.png')));u,v=project(rays@Q,*lab.shape[1::-1]);label=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  im=np.asarray(Image.open(Path('full-originals')/(p['id']+'.jpg')).convert('RGB'));u,v=project(rays@Q,*im.shape[1::-1]);im=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  pc=(B-C)@M.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*F+S/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*F+S/2-.5).astype(int);good=(z>50)&(u>=0)&(u<S)&(v>=0)&(v<S);s=np.zeros((S,S),np.uint8);s[v[good],u[good]]=1
  fixed=(distance_transform_edt(~s.astype(bool))<=5)&(label==2)&(rays[...,1]>-.02)
  fixed=cv2.erode(fixed.astype(np.uint8),np.ones((3,3),np.uint8))>0
  if fixed.sum()<200:continue
  id=f'{p["id"]}-{heading}';Image.fromarray(im).save(out/(id+'-reference.jpg'),quality=97);Image.fromarray(fixed.astype(np.uint8)*255).save(out/(id+'-mask.png'))
  rows.append({'id':id,'heading':heading,'view':{'quatWXYZ':Rotation.from_matrix(M).as_quat()[[3,0,1,2]].tolist(),'cameraWorldM':C.tolist(),'name':id},'fov':math.degrees(2*math.atan(S/(2*F))),'maskPixels':int(fixed.sum())})
json.dump(rows,open(out/'longitudinal-cases.json','w'),indent=2);print(len(rows),sum(q['maskPixels'] for q in rows),flush=True)
