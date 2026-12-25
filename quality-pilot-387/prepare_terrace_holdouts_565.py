"""Frozen independent photos of both opposing stair flights and central lower
terrace, with projected geometry region masks and semantic people exclusion.
No withheld colors enter geometry fitting."""
import json,numpy as np,math,cv2
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);p=Path('quality-pilot-387');out=p/'terrace-565-qa';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W=640;f=W/2/math.tan(math.radians(80)/2);V,U=np.mgrid[:W,:W];rows=[]
cases=[('north-stair',-52.82,[9.7,-2.4,-59.],[-65.0,-55.5]),('south-stair',-98.22,[9.7,-2.4,-89.],[-92.9,-83.8]),('central-terrace',-82.52,[9.4,-3.3,-77.],[-85.,-64.])]
for label,target,center,zrange in cases:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-target));C=np.array(q['cameraLocalM']);F=np.array(center)-C;F/=np.linalg.norm(F);right=np.cross(F,np.array([0.,1.,0.]));right/=np.linalg.norm(right);down=np.cross(F,right);R=np.stack([right,down,F]);ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(ray,axis=-1)
 def remap(I,nearest=False):
  h,w=I.shape[:2];u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(ray[...,1]/n,-1,1))/np.pi)*h-.5
  return cv2.remap(I,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 I=remap(np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB')));L=remap(np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png'))),True)
 xyz=np.array([[x,y,z] for x in [6.4,12.1] for y in [-5.15,-.55] for z in zrange]);v=(xyz-C)@R.T;v=v[v[:,2]>.05];pix=v[:,:2]/v[:,2:3]*f+W/2
 mask=np.zeros((W,W),np.uint8);hull=cv2.convexHull(np.round(pix).astype('int32'));cv2.fillConvexPoly(mask,hull,255)
 ms=(mask>0)&(~np.isin(L,[11,12,13,14,15,16,17,18,255]));ms=cv2.erode(ms.astype('u1'),np.ones((3,3),'u1'))>0
 Image.fromarray(I).save(out/(label+'-reference.png'));Image.fromarray(np.uint8(ms)*255).save(out/(label+'-mask.png'))
 rows.append({'label':label,'C':C.tolist(),'RworldToCamera':R.tolist(),'focalPx':f,'size':W,'maskPixels':int(ms.sum())})
(out/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['label'],q['maskPixels']) for q in rows])
