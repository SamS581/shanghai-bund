"""Whole-photo heldout crops with exact camera rotation and fixed building +
nearby sky masks. No heldout input is used in new skyline reconstruction."""
import json,math,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(2)
p=Path('quality-pilot-387/skyline-holdouts-506');p.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout']
W=640;f=W/(2*math.tan(math.radians(85)/2));pitch=math.radians(11)
center=np.array([math.cos(pitch),math.sin(pitch),0.]);right=np.array([0.,0.,1.]);down=np.cross(center,right);R=np.stack([right,down,center])
V,U=np.mgrid[:W,:W].astype('f4');ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
rows=[];choices=[-40.7,29.97,69.38,92.93,142.73,229.18]
for z0 in choices:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z0));r=ray@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1);a=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi));b=.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi
 A=np.asarray(Image.open('capture/holdout/'+q['id']+'-rgb.webp').convert('RGB'));L=np.asarray(Image.open('capture/holdout/'+q['id']+'-labels.png'))
 rgb=cv2.remap(A,(a*A.shape[1]/(2*np.pi)-.5).astype('f4'),(b*A.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 label=cv2.remap(L,(a*L.shape[1]/(2*np.pi)-.5).astype('f4'),(b*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 # Fixed central skyline eligible area. The physical far photo may not cover
 # full right edge; exclude water/near poles below the observed bank.
 horizon=W/2+f*math.tan(pitch);mask=np.isin(label,[2,3,4,5,6,7,8,9])&(V<horizon+4)&(U>60)&(U<W-75)
 mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'))>0
 silhouette=cv2.dilate(mask.astype('u1'),np.ones((9,9),'u1'))>0;silhouette &= (V<horizon+4)
 name=f'{q["cameraLocalM"][2]:.2f}-holdout';Image.fromarray(rgb).save(p/(name+'.png'));Image.fromarray(np.uint8(mask)*255).save(p/(name+'-mask.png'));Image.fromarray(np.uint8(silhouette)*255).save(p/(name+'-skyline-band.png'))
 rows.append({'label':name,'id':q['id'],'z':q['cameraLocalM'][2],'C':q['cameraLocalM'],'RworldToCamera':R.tolist(),'focalPx':f,'size':W,'maskPixels':int(mask.sum()),'role':'holdout'})
(p/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['label'],q['maskPixels']) for q in rows])
