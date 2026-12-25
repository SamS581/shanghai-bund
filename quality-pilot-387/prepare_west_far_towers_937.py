"""Native calibrated training crops for distant western pyramid-roof towers. No whole-photo holdouts consumed in fitting. Initial target
is a mapped center only; matches establish the actual façade plane."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
d=Path('quality-pilot-387/west-far-towers-937');d.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];W,H=1152,864; fov=26;f=W*.5/np.tan(np.deg2rad(fov*.5));yy,xx=np.mgrid[:H,:W];r=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);r/=np.linalg.norm(r,axis=-1,keepdims=True);target=np.array([-700.,108.,211.]);rows=[]
keys=[232,235,238,241,244,249,253,256,259,262,268,272,275,280,285,288,292,305];panel=Image.new('RGB',(1536,9*610),(17,17,17));dr=ImageDraw.Draw(panel)
for i,z in enumerate(keys):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=r@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 name=f'view-{z}';img=Image.fromarray(rgb);img.save(d/(name+'.jpg'),quality=96)
 g=img.copy();gd=ImageDraw.Draw(g)
 for x in range(0,W,50):
  for y in range(0,H,50):
   gd.line((x-3,y,x+3,y),fill='#ff0');gd.line((x,y-3,x,y+3),fill='#ff0')
   if x%100==0 and y%100==0:gd.text((x+3,y+3),f'{x},{y}',fill='#ff0',stroke_width=1,stroke_fill='black')
 g.save(d/(name+'-grid.jpg'),quality=91)
 img.thumbnail((768,576));px=i%2*768;py=i//2*610;panel.paste(img,(px,py));dr.text((px+8,py+580),f'{name} camera z={C[2]:.2f}',fill='white')
 rows.append({'key':name,'sourceId':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'focalPx':f,'imageSize':[W,H]})
assert len(set(q['sourceId'] for q in rows))==len(rows)
(d/'manifest-private.json').write_text(json.dumps({'sources':rows,'targetApproxM':target.tolist(),'role':'train only'},indent=2));panel.save(d/'training-views-private.jpg',quality=93)
print([(q['key'],q['cameraWorldM']) for q in rows])
