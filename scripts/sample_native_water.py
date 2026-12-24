"""Generate candidate actual water patches in a shared physical plane. Training images only.
Rectification uses approximate -5.6m water level; no motion/pattern claims."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
poses=[x for x in json.load(open('capture/poses.json'))['poses'] if x['role']=='train'];poses.sort(key=lambda a:a['cameraLocalM'][2])
out=Path('native-water-patches');out.mkdir(exist_ok=True)
rows=[];S=320
for p in poses[::12]:
 id=p['id'];C=np.array(p['cameraLocalM']);R=np.array(p['rotationCameraToWorld']);im=np.asarray(Image.open('full-originals/'+id+'.jpg'));l=np.asarray(Image.open('capture/train/'+id+'-labels.png')); 
 for dist in [13,20]:
  x,z=np.meshgrid(np.linspace(C[0]+dist,C[0]+dist+5,S),np.linspace(C[2]-2.5,C[2]+2.5,S));ray=(np.stack([x,np.full_like(x,-5.6),z],-1)-C)@R;norm=np.linalg.norm(ray,axis=-1)
  def coords(W,H):return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*W/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*H-.5).astype(np.float32)
  u,v=coords(l.shape[1],l.shape[0]);lab=cv2.remap(l,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  u,v=coords(im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);fn=f'{id}-{dist}.jpg';Image.fromarray(rgb).save(out/fn,quality=95);rows.append({'id':id,'dist':dist,'z':float(C[2]),'file':fn,'labels':dict(zip(map(str,np.unique(lab)),map(int,np.unique(lab,return_counts=True)[1])))})
sheet=Image.new('RGB',(1280,205*((len(rows)+7)//8)),(240,240,240));d=ImageDraw.Draw(sheet)
for i,r in enumerate(rows):
 x=i%8*160;y=i//8*205;sheet.paste(Image.open(out/r['file']).resize((160,160)),(x,y));d.text((x+2,y+162),str(i)+' z'+str(round(r['z']))+' d'+str(r['dist']),fill='black')
sheet.save('native-water-contact.jpg',quality=92);json.dump(rows,open(out/'manifest.json','w'),indent=2)
