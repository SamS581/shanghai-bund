"""Extract native east-facing views from the frozen calibrated training set only.
Geometry coordinates remain private. Pixel colors are real Mapillary photographs,
no generated or inpainted imagery."""
import json,math,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(2)
P=Path('quality-pilot-387/skyline-sweep-502');P.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
W,H,FOV=1024,512,95.;F=W/(2*math.tan(math.radians(FOV)/2))
v,u=np.mgrid[:H,:W].astype('f4');cy=H*.77 # keep horizon low; skyline occupies upper crop
ray=np.stack([np.ones_like(u),-(v+.5-cy)/F,(u+.5-W/2)/F],-1)
def prepare(q,W=1024,H=512):
 f=W/(2*math.tan(math.radians(FOV)/2));cy=H*.77;v,u=np.mgrid[:H,:W].astype('f4');r=np.stack([np.ones_like(u),-(v+.5-cy)/f,(u+.5-W/2)/f],-1);r=r@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1);U=np.arctan2(r[...,0],-r[...,2])%(2*np.pi);V=.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi
 A=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));L=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'))
 color=cv2.remap(A,(U*A.shape[1]/(2*np.pi)-.5).astype('f4'),(V*A.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 label=cv2.remap(L,(U*L.shape[1]/(2*np.pi)-.5).astype('f4'),(V*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 return color,label
if __name__=='__main__':
 zs=[-180,-130,-80,-30,0,25,40,55,80,110,140,180,220,260]
 chosen=[min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z)) for z in zs]
 rows=[];out=Image.new('RGB',(1024,((len(chosen)+1)//2)*284),(15,20,25));d=ImageDraw.Draw(out)
 for i,q in enumerate(chosen):
  a,b=prepare(q);z=q['cameraLocalM'][2];name=q['id'];Image.fromarray(a).save(P/(name+'.jpg'),quality=97);Image.fromarray(b).save(P/(name+'-label.png'))
  rows.append({'id':name,'z':z,'C':q['cameraLocalM'],'role':'train','shape':[H,W],'f':F,'cy':cy})
  x=(i%2)*512;y=(i//2)*284;out.paste(Image.fromarray(a).resize((512,256)),(x,y+28));d.text((x+10,y+8),f'z={z:.1f} | {name}',fill='white')
 out.save(P/'anchor-choices-private.jpg',quality=93);(P/'views-private.json').write_text(json.dumps(rows,indent=2))
