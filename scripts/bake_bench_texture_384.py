"""Rectify actual unoccupied training bench wood top and front stone/trim
from full original panorama. Perspective source was manually corner marked;
no heldout pixels or people sampled. Unobserved end/back colors estimated."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1);o=Path('bench-texture-384');o.mkdir(exist_ok=True);q=json.load(open('bench-train-383/views.json'))[3];role=next(p for p in json.load(open('capture/poses.json'))['poses'] if p['id']==q['photoId']);assert role['role']=='train';I=np.asarray(Image.open('full-originals/'+role['id']+'.jpg').convert('RGB'));R=np.array(q['RworldToCam']);C=np.array(role['rotationCameraToWorld']);S=q['size'];f=q['focal'];top=np.array([[478,628],[661,605],[673,614],[495,638]],'f4');front=np.array([[495,638],[673,614],[673,637],[495,661]],'f4');rows=[]
for name,quad,W,H in [('top',top,1024,116),('front',front,1024,116)]:
 # Sample slightly within the labeled source surface to avoid edge bleed.
 center=quad.mean(0);quad=center+(quad-center)*.97;M=cv2.getPerspectiveTransform(np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4'),quad);Y,X=np.mgrid[:H,:W].astype('f4');uv=np.stack([X,Y,np.ones_like(X)],-1)@M.T;u=uv[...,0]/uv[...,2];v=uv[...,1]/uv[...,2];ray=np.stack([(u+.5-S/2)/f,(v+.5-S/2)/f,np.ones_like(u)],-1)@R@C;nn=np.linalg.norm(ray,axis=-1);x=((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*I.shape[1]/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(ray[...,1]/nn,-1,1))/np.pi)*I.shape[0]-.5).astype('f4');a=cv2.remap(I,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);Image.fromarray(a).save(o/f'bench-west-{name}-384.webp',quality=96,method=6);rows.append({'face':name,'width':W,'height':H,'medianRGB':(np.median(a.reshape(-1,3),axis=0)/255).tolist(),'nativeApproxSpanPixels':float(np.linalg.norm([x[0,-1]-x[0,0],y[0,-1]-y[0,0]]))})
(o/'report.json').write_text(json.dumps({'trainingViewCount':1,'faces':rows,'limits':'Actual original training photo, unoccupied top/front, rectified. End and rear surfaces estimated based on observed materials. No heldout texture.'},indent=2));print(rows)
