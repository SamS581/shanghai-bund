"""Rectify manually reviewed training-only, person-free vendor display patches
from full-resolution panoramas; exact marks reside in private JSON.
These depict source product display colors; geometry/illumination are inferred."""
import json,zipfile,numpy as np,cv2
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
P=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-remaining-rail-reference-cameras-private.json'))}
marks=json.load(open(R/'original-corridor-vendor-display-marks-private.json'));native={}
for file in sorted(Path('restore/native-route').glob('*train*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:native[str(q['id'])]=z
cv2.setNumThreads(1)
for name,mark in marks.items():
 i=mark['row'];q=P[i];a=C[i];assert q['role']==a['part']=='train';id=str(q['id'])
 W,H=384,320
 src=np.float32(mark['quad']);dst=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
 h=cv2.getPerspectiveTransform(dst,src);u,v=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));uv=cv2.perspectiveTransform(np.stack([u,v],-1),h)
 ray=np.concatenate([(uv-np.array(a['principal'],np.float32))/a['focalPx'],np.ones((H,W,1),np.float32)],axis=-1)@np.asarray(a['cameraFrame'],np.float32);ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
 l=ray@np.asarray(q['rotationCameraToWorld'],np.float32);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1))
 im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);assert im.shape[:2]==(3840,7680)
 px=cv2.remap(im,((theta/(2*np.pi)+.5)*7680-.5).astype(np.float32),np.clip((.5-e/np.pi)*3840-.5,0,3839).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 rgb=px[...,::-1].astype(np.float32)/255
 # Preserve display design and color while avoiding an emissive white slab;
 # photometric radiance was not measured.
 rgb=np.clip((rgb-.04)*.84+.04,0,1)
 Image.fromarray(np.uint8(rgb*255)).save(R/f'original-corridor-vendor-display-{name}-private.png')
 print(name, 'source row',i,'native rectification',W,H)
