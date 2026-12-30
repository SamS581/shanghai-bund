"""Training-only/held virtual crops along shoreline using frozen source pose.
Promenade fixture shape and apparent radiance reference, not photometry."""
import io,json,zipfile,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];role=sys.argv[1];rows=[73,75,76,77,78,80,81,82,83]if role=='train'else[72,79,85];W,H=1200,800;F=1100.;pr=np.array([W/2,H/2]);x,y=np.meshgrid((np.arange(W)+.5-pr[0])/F,(np.arange(H)+.5-pr[1])/F);ray0=np.stack([x,y,np.ones_like(x)],-1);cams=[]
for row in rows:
 p=poses[row];assert p['role']==role;O=B@np.array(p['cameraLocalM']);target=json.load((P/'middle-pier-target-rough-private.json').open())['target'];fwd=np.array(target)-O;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(fwd,right);A=np.array([right,down,fwd]);ray=ray0@A;ray/=np.linalg.norm(ray,axis=-1)[...,None];ray=ray@B;l=ray@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-rgb.webp'))).convert('RGB'));h,w=im.shape[:2];coords=[(.5-e/np.pi)*h-.5,((theta/(2*np.pi)+.5)%1)*w-.5];col=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(col.astype(np.uint8)).save(P/f'middle-pier-target-{row}-{role}-private.jpg',quality=95);cams.append(dict(row=row,role=role,cameraLocalM=p['cameraLocalM'],nativeFrame=A.tolist(),focal=F,principal=pr.tolist(),size=[W,H]))
(P/f'middle-pier-target-{role}-cameras-private.json').write_text(json.dumps(cams,indent=2))
for j in range(0,len(rows),3):
 out=Image.new('RGB',(1200,800));
 for i,row in enumerate(rows[j:j+3]):
  z=Image.open(P/f'middle-pier-target-{row}-{role}-private.jpg').resize((600,400));d=ImageDraw.Draw(z);d.text((10,8),str(row),fill='white',stroke_width=1,stroke_fill='black');out.paste(z,((i%2)*600,(i//2)*400))
 out.save(P/f'middle-pier-target-{role}-contact-{j//3}-private.jpg',quality=95)
