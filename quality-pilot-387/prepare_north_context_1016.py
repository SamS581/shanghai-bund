"""Prepare calibrated original telephoto crops of the northern city skyline.
Freeze whole-photo reserves separately. Nothing here projects onto the 3D scene."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;out=p/'north-context-1016';out.mkdir(exist_ok=True)
poses=json.load(open('capture/poses.json'))['poses'];T=np.array([340.,93.,-1050.]);W,H=900,640;F=1700.;yy,xx=np.mgrid[:H,:W];rays=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1);rows=[]
for role,zs in [('train',[-190,-140,-90,-20,60,150,250]),('holdout',[-164,-82,125])]:
 grid=Image.new('RGB',(W*2,(H+22)*((len(zs)+1)//2)),'#222222');draw=ImageDraw.Draw(grid)
 for i,z in enumerate(zs):
  q=min([q for q in poses if (q['role']=='train')==(role=='train')],key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=rays@R@np.array(q['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
  sid=q['id'];im=np.array(Image.open(Path('native-route-'+role)/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];a=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'{role}-{round(C[2])}';I=Image.fromarray(a);I.save(out/(name+'-private.png'));xy=(i%2*W,i//2*(H+22));grid.paste(I,xy);draw.text((xy[0]+5,xy[1]+H+3),name,fill='white')
  rows.append({'name':name,'role':role,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W]})
 grid.save(out/(role+'-grid-private.jpg'),quality=92)
(out/'views-1016-private.json').write_text(json.dumps(rows,indent=2));print([(q['name'],q['role']) for q in rows])
