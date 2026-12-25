"""Freeze independent, train-location-directed vendor camera crops.
No selection based on withheld colors; candidate source measurements only.
"""
import json,numpy as np,math,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');out=p/'vendor-561-qa';out.mkdir(exist_ok=True);groups=json.load(open(p/'vendor-profile-559/measurement-private.json'))['clusters'];poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];W=640;f=W/2/math.tan(math.radians(66)/2);V,U=np.mgrid[:W,:W];rows=[]
for g in groups:
 a=np.array(list(g['corners'].values()));apex=np.array(g['umbrellaApex']);center=(a.mean(0)+apex)/2;center[1]=a.mean(0)[1]+.22
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-center[2]));C=np.array(q['cameraLocalM']);F=center-C;F/=np.linalg.norm(F);right=np.cross(F,np.array([0.,1.,0.]));right/=np.linalg.norm(right);down=np.cross(F,right);R=np.stack([right,down,F]);ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(ray,axis=-1)
 def remap(I,nearest=False):
  h,w=I.shape[:2];u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(ray[...,1]/n,-1,1))/np.pi)*h-.5
  return cv2.remap(I,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 I=remap(np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB')));L=remap(np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png'))),True)
 def proj(j):
  v=(j-C)@R.T;return v[:,:2]/np.maximum(v[:,2:3],.001)*f+W/2
 mask=Image.new('L',(W,W));draw=ImageDraw.Draw(mask)
 for lo,hi in [(a.min(0)-[.10,.12,.10],a.max(0)+[.7,.08,.10]),(apex-[1.2,2.5,1.3],apex+[1.2,.02,1.3])]:
  v=proj(np.asarray([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]));m0=v.min(0);m1=v.max(0);draw.rectangle((float(m0[0]),float(m0[1]),float(m1[0]),float(m1[1])),fill=255)
 # exclude people and temporary moving vehicles.
 ms=(np.asarray(mask)>0)&(~np.isin(L,[11,12,13,14,15,16,17,18,255]));ms=cv2.erode(ms.astype('u1'),np.ones((3,3),'u1'))>0
 label=g['label']+'-holdout';Image.fromarray(I).save(out/(label+'-reference.png'));Image.fromarray(np.uint8(ms)*255).save(out/(label+'-mask.png'))
 rows.append({'label':label,'C':C.tolist(),'RworldToCamera':R.tolist(),'focalPx':f,'size':W,'maskPixels':int(ms.sum())})
(out/'cases-private.json').write_text(json.dumps(rows,indent=2));print([(q['label'],q['maskPixels']) for q in rows])
