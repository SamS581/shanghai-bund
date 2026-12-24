"""Training-only rectified west views for manually matching actual bench
corners; source imagery retained, exact camera geometry and labels used.
"""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1);out=Path('bench-train-383');out.mkdir(exist_ok=True);p=json.load(open('capture/poses.json'))['poses'];train=sorted([q for q in p if q['role']=='train' and 217<q['cameraLocalM'][2]<242],key=lambda q:q['cameraLocalM'][2]);S=1024;fov=82.;f=S/2/np.tan(np.radians(fov/2));Y,X=np.mgrid[:S,:S].astype('f4');fw=np.array([-1.,-.13,0.]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);rays=np.stack([(X+.5-S/2)/f,(Y+.5-S/2)/f,np.ones_like(X)],-1)@R;rows=[];g=Image.new('RGB',(3*512,((len(train)+2)//3)*250),'#111');d=ImageDraw.Draw(g)
for j,q in enumerate(train):
 v=rays@np.array(q['rotationCameraToWorld']);nn=np.linalg.norm(v,axis=-1);im=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));u=((np.arctan2(v[...,0],-v[...,2])%(2*np.pi))*im.shape[1]/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(v[...,1]/nn,-1,1))/np.pi)*im.shape[0]-.5).astype('f4');a=cv2.remap(im,u,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'bench-train-{j}';Image.fromarray(a).save(out/(name+'.jpg'),quality=95);x=j%3*512;yy=j//3*250;g.paste(Image.fromarray(a).crop((0,390,1024,840)).resize((512,225),Image.Resampling.LANCZOS),(x,yy+24));d.text((x+4,yy+4),f'{j} train z={q["cameraLocalM"][2]:.2f} / crop y390–840',fill='white');rows.append({'ordinal':j,'photoId':q['id'],'cameraWorldM':q['cameraLocalM'],'RworldToCam':R.tolist(),'size':S,'focal':f})
g.save(out/'bench-grid.jpg',quality=95);(out/'views.json').write_text(json.dumps(rows,indent=2));print('train views',len(rows))
