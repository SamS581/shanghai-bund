"""Confirm whether late-2026 Lot 91 construction is visible in original
promenade training panoramas. Frozen whole-photo holdouts prepared for evaluation only; never fit geometry to these images.
Mapped construction boundary and official project description are evidence,
not full final tower geometry."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');out=p/'north-context-mapillary-1214/lot91-1227/reserve-1267';out.mkdir(exist_ok=True);poses=json.load(open('capture/poses.json'))['poses'];T=np.array([1147.,305.,-1672.]);W,H=800,600;F=1700.;yy,xx=np.mgrid[:H,:W];rays=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1);rows=[];zs=[-230,200]
grid=Image.new('RGB',(W*2,(H+22)*((len(zs)+1)//2)),'#222');dr=ImageDraw.Draw(grid)
for i,z in enumerate(zs):
 q=min([q for q in poses if q['role']=='holdout'],key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=rays@R@np.array(q['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 sid=q['id'];im=np.array(Image.open(Path('native-route-holdout')/(sid+'.jpg')).convert('RGB'));h,w=im.shape[:2];a=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);I=Image.fromarray(a);name=f'holdout-{round(C[2])}';I.save(out/(name+'-private.png'));g=ImageDraw.Draw(I);g.ellipse((W/2-6,H/2-6,W/2+6,H/2+6),outline='lime',width=2);xy=(i%2*W,i//2*(H+22));grid.paste(I,xy);dr.text((xy[0]+3,xy[1]+H+3),name+' | green = approximate street roof projection',fill='white');rows.append({'name':name,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W]})
grid.save(out/'holdout-grid-private.jpg',quality=94);(out/'holdout-views-private.json').write_text(json.dumps(rows,indent=2))
