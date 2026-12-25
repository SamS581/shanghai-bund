"""Freeze actual held-out 640x320 native source crop and fixed silhouette ROI
from the independent 977 geometric audit before actual rendering."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');d=p/'peace-rear-cap-977'
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']!='train']
q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]+82));W,H=640,320;F=W/(2*np.tan(np.deg2rad(54)));yy,xx=np.mgrid[:H,:W]
fw=np.array([-.14,.12,-1.]);fw/=np.linalg.norm(fw);x=np.cross(fw,[0,1,0]);x/=np.linalg.norm(x);y=np.cross(fw,x);R=np.stack([x,y,fw])
ray=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)@R;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);ray=ray@np.array(q['rotationCameraToWorld'])
U=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
im=np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];A=cv2.remap(im,(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);Image.fromarray(A).save(d/'reserve-native-978-private.png')
g=json.load(open(p/'west-context-959-faces-private.json'));idx=next(i for i,v in enumerate(g) if v['object']=='solid building 177998986')
with open(d/'baseline-private.bin','rb') as z:
 z.seek(14*W*H*8);ID0=np.frombuffer(z.read(W*H*4),np.int32).reshape(H,W)
with open(d/'candidate-private.bin','rb') as z:
 z.seek(14*W*H*8);ID1=np.frombuffer(z.read(W*H*4),np.int32).reshape(H,W)
m=(ID0==idx)&(ID1!=idx);assert m.sum()>100
roi=cv2.dilate(m.astype('u1'),np.ones((13,13),'u1'))>0
Image.fromarray(roi.astype('u1')*255).save(d/'fixed-cap-roi-978-private.png')
meta={'cameraWorldM':q['cameraLocalM'],'R':R.tolist(),'resolution':[W,H],'fovDeg':108,'focalPx':F,'roiPixels':int(roi.sum()),'role':'whole-photo-holdout','limits':'Fixed geometric change mask dilated 6px; no holdout color used in cap fit.'};(d/'reserve-978-private.json').write_text(json.dumps(meta,indent=2));print(meta)
