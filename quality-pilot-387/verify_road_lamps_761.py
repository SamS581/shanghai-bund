"""Training-only crops around strongest possible stationary lower-street
lamp grid points. Visual identity must be confirmed before any fixture
model uses the anchors."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'street-lights-755';rows=json.load(open(d/'anchors-private.json'))['rows'];tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];W=H=768;f=.5/np.tan(np.deg2rad(27));xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);v=np.stack([(xx/W-.5)/f,(yy/H-.5)/f,np.ones((H,W))],axis=-1);v/=np.linalg.norm(v,axis=-1,keepdims=True)
for i in [0,1,2,5]:
 X=np.array(rows[i]['centerXYZ']);z=X[2];ims=[]
 for offset in [-16,3,20]:
  q=min(tr,key=lambda t:abs(t['cameraLocalM'][2]-(z+offset)));C=np.array(q['cameraLocalM']);target=X.copy();target[1]-=2.4;fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);Y=v@R@np.array(q['rotationCameraToWorld']);u=np.arctan2(Y[...,0],-Y[...,2])%(2*np.pi)/(2*np.pi);vv=.5-np.arcsin(np.clip(Y[...,1],-1,1))/np.pi;im=np.array(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));img=cv2.remap(im,(u*im.shape[1]-.5).astype('f4'),(vv*im.shape[0]-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);im=Image.fromarray(img);draw=ImageDraw.Draw(im);A=(X-C)@R.T;px=(.5+f*A[0]/A[2])*W;py=(.5+f*A[1]/A[2])*H;draw.ellipse((px-9,py-9,px+9,py+9),outline='cyan',width=3);draw.text((5,5),f'anchor {i}, actual training z {C[2]:.1f}',fill='white',stroke_width=1,stroke_fill='black');ims.append(im)
 contact=Image.new('RGB',(W*3,H))
 for j,im in enumerate(ims):contact.paste(im,(j*W,0))
 contact.thumbnail((1536,768));contact.save(d/f'anchor-{i}-verification-private.jpg',quality=94)
