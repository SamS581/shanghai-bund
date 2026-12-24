import json, numpy as np, cv2
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image
q=json.load(open('capture/poses.json'))['poses'];hold=sorted([x for x in q if x['role']=='holdout'],key=lambda x:x['cameraLocalM'][2]);sel=[hold[i] for i in np.linspace(1,len(hold)-2,7,dtype=int)]
out=Path('west-qa-inputs');out.mkdir(exist_ok=True)
N=512;f=N/2/np.tan(np.deg2rad(76/2))
R=np.array([[0,0,-1],[0,-1,0],[-1,0,0]],np.float32)
rvec=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist()
x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,(np.arange(N,dtype=np.float32)+.5-N/2)/f);ray=np.stack([x,y,np.ones_like(x)],-1)@R
def pano(v,w,h):
 n=np.linalg.norm(v,axis=-1);return (np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*h-.5).astype(np.float32)
cases=[]
for p in sel:
 id=p['id'];Q=np.array(p['rotationCameraToWorld'],np.float32);im=np.asarray(Image.open('full-originals/'+id+'.jpg'));la=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'))
 a,b=pano(ray@Q,im.shape[1],im.shape[0]);rgb=cv2.remap(im,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 a,b=pano(ray@Q,la.shape[1],la.shape[0]);l=cv2.remap(la,a,b,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 k=np.isin(l,[2,3,4,5,6,7,8,9]);mask=cv2.erode(np.uint8(k)*255,np.ones((3,3),np.uint8));Image.fromarray(rgb).save(out/(id+'-ref.jpg'),quality=95);Image.fromarray(mask).save(out/(id+'-mask.png'))
 cases.append({'id':id,'view':{'name':id+'_west','quatWXYZ':rvec,'cameraWorldM':p['cameraLocalM']},'fov':76})
json.dump(cases,open(out/'west-cases.json','w'),indent=2)
