import json, numpy as np, cv2
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image
p=json.load(open('capture/poses.json'))['poses'];hold={q['id']:q for q in p if q['role']=='holdout'};ws=json.load(open('west-qa-inputs/west-cases.json'));out=Path('east-qa-inputs');out.mkdir(exist_ok=True)
N=512;f=N/2/np.tan(np.deg2rad(76/2));front=np.array([.99034166336,.138647839427,0.],np.float32);right=np.array([0,0,1.],np.float32);R=np.stack([right,-np.cross(right,front),front]);quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist()
x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);ray=np.stack([x,y,np.ones_like(x)],-1)@R
def pano(v,w,h):
 n=np.linalg.norm(v,axis=-1);return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*h-.5).astype(np.float32)
cases=[]
for c in ws:
 q=hold[c['id']];id=q['id'];Q=np.asarray(q['rotationCameraToWorld'],np.float32);im=np.asarray(Image.open('full-originals/'+id+'.jpg'));la=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'))
 u,v=pano(ray@Q,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 u,v=pano(ray@Q,la.shape[1],la.shape[0]);l=cv2.remap(la,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 k=(l==2)&(ray[...,1]>.0);mask=cv2.erode(np.uint8(k)*255,np.ones((3,3),np.uint8));Image.fromarray(rgb).save(out/(id+'-ref.jpg'),quality=95);Image.fromarray(mask).save(out/(id+'-mask.png'))
 cases.append({'id':id,'view':{'name':id+'_east','quatWXYZ':quat,'cameraWorldM':q['cameraLocalM']},'fov':76})
json.dump(cases,open(out/'east-cases.json','w'),indent=2)
