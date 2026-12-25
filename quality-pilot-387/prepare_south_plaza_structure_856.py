"""Training-only calibrated perspective crops of the prominent curved
plaza structure in the actual southern capture. Prepare point-matching
views without reading any held-out photos. Its identity/function is
not assumed; actual geometric controls will be measured next."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'south-plaza-structure-856';d.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];W=1152;H=864;fov=78.;f=.5*W/np.tan(np.deg2rad(fov*.5));yy,xx=np.mgrid[:H,:W];r=np.stack([(xx+.5-W*.5)/f,(yy+.5-H*.5)/f,np.ones_like(xx)],-1);r=r/np.linalg.norm(r,axis=-1,keepdims=True);target=np.array([17.,-2.0,209.])
keys=[175,183,191,199,207,215,223,231,239,247];rows=[]
panel=Image.new('RGB',(1536,5*610),(20,20,20));dr=ImageDraw.Draw(panel)
for i,z in enumerate(keys):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right,down,fw]);a=r@R@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 label=f'view-{z}';img=Image.fromarray(rgb);img.save(d/(label+'.jpg'),quality=94);g=img.copy();gd=ImageDraw.Draw(g)
 for x in range(0,W,100):
  for y in range(0,H,100):gd.line((x-4,y,x+4,y),fill='#ff0');gd.line((x,y-4,x,y+4),fill='#ff0');gd.text((x+3,y+3),f'{x},{y}',fill='#ff0',stroke_width=1,stroke_fill='black')
 g.save(d/(label+'-grid.jpg'),quality=93)
 img.thumbnail((768,576));px=i%2*768;py=i//2*610;panel.paste(img,(px,py));dr.text((px+8,py+579),f'{label}, camera z={C[2]:.2f}',fill='white')
 rows.append({'key':label,'sourceId':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'focalPx':f,'imageSize':[W,H]})
assert len(set(q['sourceId'] for q in rows))==len(rows)
(d/'manifest-private.json').write_text(json.dumps({'sources':rows,'targetApproxM':target.tolist(),'role':'train only'},indent=2));panel.save(d/'training-views-private.jpg',quality=93)
print([(q['key'],q['cameraWorldM']) for q in rows])
