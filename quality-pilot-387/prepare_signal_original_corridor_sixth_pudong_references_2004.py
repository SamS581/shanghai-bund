"""Generate exact source-only wider Pudong-facing reference crops from native training
panoramas. Separate whole-photo heldouts are cropped only for evaluation."""
import json,zipfile,numpy as np,cv2,sys
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');P=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses'];C=np.array([q['cameraLocalM']for q in P]);role=sys.argv[1] if len(sys.argv)>1 else 'train';assert role in ('train','holdout');rows=[148,150,152,154,156,160,162,165,166,168,170] if role=='train' else [151,158,164,169];native={}
for file in sorted(base.glob('*'+role+'*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']==role
 for q in m['images']:native[str(q['id'])]=z
W,H=1100,700;f=650.;u,v=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)
out=[];sheet=Image.new('RGB',(960,326*((len(rows)+1)//2)),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate(rows):
 q=P[i];assert q['role']==role;p=C[min(i+3,len(C)-1)]-C[max(i-3,0)];p[1]=0;p/=np.linalg.norm(p);# Source coordinate x/z plane, east toward river (camera-facing path right).
 left=np.cross(np.array([0.,1.,0.]),p);z=-.35*p-left;z[1]=.065;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A.astype(np.float32);rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@np.asarray(q['rotationCameraToWorld'],np.float32);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));id=str(q['id']);im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);assert im.shape[:2]==(3840,7680);x=((theta/(2*np.pi)+.5)*7680-.5).astype(np.float32);y=np.clip((.5-e/np.pi)*3840-.5,0,3839).astype(np.float32);px=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);pic=Image.fromarray(px[...,::-1]);pic.save(R/f'original-corridor-sixth-pudong-{i}-{role}-source-private.jpg',quality=96,subsampling=0)
 out.append(dict(row=i,part=role,cameraLocalM=q['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]));sheet.paste(pic.resize((480,306)),(480*(j%2),326*(j//2)+20));draw.text((480*(j%2)+4,326*(j//2)+4),f'{role} {i}',fill='white')
sheet.save(R/f'original-corridor-sixth-pudong-{role}-sheet-private.jpg',quality=93);(R/f'original-corridor-sixth-pudong-{role}-cameras-private.json').write_text(json.dumps(out,indent=2));print('prepared',len(out),role,'reference viewpoints')
