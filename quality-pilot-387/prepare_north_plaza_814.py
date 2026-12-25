"""Recover actual source-camera perspective of the broad western stair
at the north end of the walk. Only designated training panoramas."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387');d=p/'north-plaza-814';d.mkdir(exist_ok=True)
tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -202<q['cameraLocalM'][2]<-183]
W=H=1000;f=.5/np.tan(np.deg2rad(47));Y,X=np.mgrid[:H,:W];ray=np.stack([(X+.5-W/2)/(W*f),(Y+.5-H/2)/(H*f),np.ones_like(X)],-1)
rows=[]
for k,q in enumerate(tr):
 C=np.array(q['cameraLocalM']);target=np.array([-12.,-1.,-198.]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);r=ray@R@np.array(q['rotationCameraToWorld']);D=np.linalg.norm(r,axis=-1);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(r[...,1]/D,-1,1))/np.pi
 im=Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB');im.thumbnail((4800,2400));im=np.array(im);h,w=im.shape[:2];uv=[np.clip(v*h-.5,0,h-1),(u*w-.5)%w];rgb=np.stack([map_coordinates(im[:,:,i],uv,order=1,mode='wrap') for i in range(3)],-1).astype('u1')
 key=f'stair-{k}';im=Image.fromarray(rgb);im.save(d/(key+'-private.jpg'),quality=94);dr=ImageDraw.Draw(im)
 for a in range(0,W,50):
  dr.line([(a,0),(a,H)],fill=(170,165,25),width=1);dr.text((a+2,3),str(a),fill='white',stroke_width=1,stroke_fill='black')
 for a in range(0,H,50):
  dr.line([(0,a),(W,a)],fill=(170,165,25),width=1);dr.text((2,a+3),str(a),fill='white',stroke_width=1,stroke_fill='black')
 im.save(d/(key+'-grid-private.jpg'),quality=90);rows.append({'name':key,'id':q['id'],'C':C.tolist(),'R':R.tolist(),'focalPx':f*W,'size':W,'role':'train'})
(d/'sources-private.json').write_text(json.dumps(rows,indent=2));print('814',[(q['name'],q['C'][2]) for q in rows],flush=True)
