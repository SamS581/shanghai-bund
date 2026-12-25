"""Generate perspective observation images at train and reserved source cameras.
Native panorama is only resampled; no inpainting. East-facing at 20 deg down."""
import json,math,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/rail-route-sources-491');p.mkdir(exist_ok=True)
poses=json.load(open('capture/poses.json'))['poses']; rows=[]
W=384;f=W/2/math.tan(math.radians(95)/2)
center=np.array([math.cos(math.radians(20)),-math.sin(math.radians(20)),0.]);right=np.array([0.,0.,1.]);down=np.cross(center,right)
R=np.stack([right,down,center]);assert np.allclose(R@R.T,np.eye(3))
V,U=np.mgrid[0:W,0:W];ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
def bilinear(img,u,v):
 H,W=img.shape[:2];i=np.floor(u).astype(int);j=np.clip(np.floor(v).astype(int),0,H-1);tx=u-i;ty=np.clip(v-j,0,1)
 return np.uint8(np.clip((img[j,i%W]*(1-tx)[...,None]+img[j,(i+1)%W]*tx[...,None])*(1-ty)[...,None]+(img[np.minimum(j+1,H-1),i%W]*(1-tx)[...,None]+img[np.minimum(j+1,H-1),(i+1)%W]*tx[...,None])*ty[...,None],0,255))
for q in sorted(poses,key=lambda q:q['cameraLocalM'][2]):
 z=q['cameraLocalM'][2]
 if q['role']!='train' or abs(z-min([-190,-150,-100,-50,0,40,80,130,170,210,250,285],key=lambda k:abs(z-k)))>2.2:continue
 file=Path('full-originals')/(q['id']+'.jpg') if q['role']=='train' else Path('capture/holdout')/(q['id']+'-rgb.webp')
 I=np.array(Image.open(file).convert('RGB'));r=ray@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1);u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*I.shape[1]/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*I.shape[0]-.5
 J=bilinear(I,u,v);name=f'{z:.2f}-{q["role"]}';Image.fromarray(J).save(p/(name+'.jpg'),quality=95)
 rows.append({'label':name,'role':q['role'],'z':z,'C':q['cameraLocalM'],'RworldToCamera':R.tolist(),'focalPx':f,'size':W})
out=Image.new('RGB',(4*384,math.ceil(len(rows)/4)*414),(23,25,28));d=ImageDraw.Draw(out)
for i,q in enumerate(rows):
 x=i%4*384;y=i//4*414;im=Image.open(p/(q['label']+'.jpg')).resize((384,384));out.paste(im,(x,y+30));d.text((x+8,y+8),q['label'],fill='white')
out.save(p/'contact.jpg',quality=91);(p/'cases-private.json').write_text(json.dumps(rows,indent=2))
