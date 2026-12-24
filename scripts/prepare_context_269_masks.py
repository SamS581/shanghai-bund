"""Frozen whole-photo endpoint context evaluation masks (no colors used in geometry)."""
from pathlib import Path
from PIL import Image
import numpy as np,cv2,json,math
from reconstruct_longitudinal_stereo_252 import basis,project
cv2.setNumThreads(1)
out=Path('context-qa-269');out.mkdir(exist_ok=True)
poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']}
S=512;F=650*S/768;X,Y=np.meshgrid((np.arange(S,dtype=np.float32)+.5-S/2)/F,(np.arange(S,dtype=np.float32)+.5-S/2)/F)
for c in json.load(open('longitudinal-qa-252/longitudinal-cases.json')):
 p=poses[c['id'].rsplit('-',1)[0]];M,_=basis(c['heading']);ray=M[2]+X[...,None]*M[0]+Y[...,None]*M[1]
 lab=np.asarray(Image.open(Path('capture/holdout')/(p['id']+'-labels.png')));u,v=project(ray@np.array(p['rotationCameraToWorld'],np.float32),*lab.shape[1::-1]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 C=np.array(p['cameraLocalM']);D=(C[1]+2)/np.maximum(-ray[...,1],1e-4);zz=C[2]+D*ray[...,2]
 # Only evaluate visible static ground outside the capture interval, plus
 # a fixed broader band of all static scene pixels below the optical horizon.
 m=(ray[...,1]<-.005)&((zz<-208)|(zz>302.075))&np.isin(l,[0,1]);s=(ray[...,1]<.04)&np.isin(l,[0,1,2,3,4,5,6,7,8,9])
 for tag,b in [('endpoint',m),('static',s)]:
  b=cv2.erode(b.astype(np.uint8),np.ones((3,3),np.uint8));Image.fromarray(b*255).save(out/(c['id']+'-'+tag+'.png'))
 print(c['id'],m.sum(),s.sum())
