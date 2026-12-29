"""Prepare native training-only walking-side reference views for foreground fixes.
No holdout data or images are introduced into the source model.
"""
import io,json,zipfile,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=json.loads((R/'original-corridor-middle-pudong-train-cameras-private.json').read_text());assert all(q['part']=='train' for q in C);native={}
for path in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(path);meta=json.loads(z.read('manifest.json'));assert meta['role']=='train'
 for q in meta['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
W,H,f=1600,1000,1050.;rows=[];sheet=Image.new('RGB',(1200,390*((len(C)+1)//2)),'#222');draw=ImageDraw.Draw(sheet)
for j,c in enumerate(C):
 i=c['row'];p=poses[i];assert p['role']=='train';z=np.asarray(c['cameraFrame'])[2].copy();z[1]=-.24;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]).astype(np.float32);x,y=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);ray=np.stack([(x-W/2)/f,(y-H/2)/f,np.ones_like(x)],-1)@A;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);local=ray@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-local[...,0],local[...,2]);el=np.arcsin(np.clip(local[...,1],-1,1));s=(theta/(2*np.pi)+.5)%1;t=.5-el/np.pi;id=str(p['id']);im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);img=cv2.remap(im,(s*im.shape[1]-.5).astype(np.float32),np.clip(t*im.shape[0]-.5,0,im.shape[0]-1).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);del im;cv2.imwrite(str(R/f'original-corridor-middle-foreground-{i}-train-source-private.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,96]);lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));h,w=lab.shape;labels=lab[np.clip((t*h).astype(int),0,h-1),np.minimum((s*w).astype(int),w-1)];Image.fromarray(labels.astype(np.uint8)).save(R/f'original-corridor-middle-foreground-{i}-train-labels-private.png');rows.append(dict(row=i,part='train',cameraLocalM=c['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]));X=(j%2)*600;Y=(j//2)*390;sheet.paste(Image.fromarray(img[...,::-1]).resize((600,375)),(X,Y+15));draw.text((X+4,Y+1),f'Training {i}: real waterfront foreground',fill='white');print('training foreground',i,flush=True)
(R/'original-corridor-middle-foreground-train-cameras-private.json').write_text(json.dumps(rows,indent=2));sheet.save(R/'original-corridor-middle-foreground-train-sheet-private.jpg',quality=94)
