"""Calibrated native training and held-out crops of the candidate southern
mapped Finance/Orient cluster. Reserved images are rendered separately, not
used in manual landmark fitting."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'south-finance-981';d.mkdir(exist_ok=True)
poses=json.load(open('capture/poses.json'))['poses'];T=np.array([166.,84.,638.]);W,H=800,680;F=1250.
yy,xx=np.mgrid[:H,:W];ray=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)
rows=[]
for role,zs in [('train',[20,60,100,150,190,235,285]),('holdout',[49.8,142.7,229.2])]:
 grid=Image.new('RGB',(1600,((len(zs)+1)//2)*(H+24)),'#222');g=ImageDraw.Draw(grid)
 for i,z in enumerate(zs):
  q=min([v for v in poses if (v['role']=='train')==(role=='train')],key=lambda q:abs(q['cameraLocalM'][2]-z))
  C=np.array(q['cameraLocalM']);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw])
  rays=ray@R;rays=rays@np.asarray(q['rotationCameraToWorld']);rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
  U=np.mod(np.arctan2(rays[...,0],-rays[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(rays[...,1],-1,1))/np.pi
  sid=q['id'];A=np.asarray(Image.open(Path('native-route-'+role)/(sid+'.jpg')).convert('RGB'));h,w=A.shape[:2]
  crop=cv2.remap(A,(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  name=f'{role}-{round(C[2])}';Image.fromarray(crop).save(d/(name+'-private.png'))
  im=Image.fromarray(crop);dr=ImageDraw.Draw(im)
  for x in range(100,W,100):dr.line((x,0,x,H),fill='#44aa44',width=1);dr.text((x+3,5),str(x),fill='#ffff00',stroke_width=1,stroke_fill='black')
  for y in range(100,H,100):dr.line((0,y,W,y),fill='#44aa44',width=1);dr.text((4,y+3),str(y),fill='#ffff00',stroke_width=1,stroke_fill='black')
  xy=(i%2*W,i//2*(H+24));grid.paste(im,xy);g.text((xy[0]+5,xy[1]+H+4),name,fill='white')
  rows.append({'name':name,'role':role,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W]})
 grid.save(d/(role+'-grid-private.jpg'),quality=95)
(d/'views-981-private.json').write_text(json.dumps(rows,indent=2))
