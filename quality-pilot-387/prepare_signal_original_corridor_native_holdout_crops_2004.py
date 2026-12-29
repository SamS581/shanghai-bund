"""Generate matching same-camera source views from the separately stored
original 7680x3840 withheld panoramas. For evaluation only; no training
atlas script reads the holdout archive."""
import json,zipfile,io,numpy as np,cv2,sys
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');region=sys.argv[1] if len(sys.argv)>1 else 'fourth';assert region in ('third','fourth','fifth','sixth');C=json.load(open(R/f'original-corridor-{region}-reserve-cameras-private.json'));z=zipfile.ZipFile(base/'Bund-Native-Route-holdout-01.zip');M=json.loads(z.read('manifest.json'));assert M['role']=='holdout';ids={str(x['id'])for x in M['images']};P=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses']
for q in C:
 row=q['row'];p=P[row];id=str(p['id']);assert q['part']=='holdout' and p['role']=='holdout' and id in ids;W,H=q['resolution'];x,y=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);l=np.stack([(x-q['principal'][0])/q['focalPx'],(y-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.array(q['cameraFrame'],dtype=np.float32);l/=np.linalg.norm(l,axis=-1,keepdims=True);r=l@np.array(p['rotationCameraToWorld'],dtype=np.float32);theta=np.arctan2(-r[...,0],r[...,2]);e=np.arcsin(np.clip(r[...,1],-1,1));img=cv2.imdecode(np.frombuffer(z.read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);assert img.shape[:2]==(3840,7680);u=((theta/(2*np.pi)+.5)*7680-.5).astype(np.float32);v=np.clip((.5-e/np.pi)*3840-.5,0,3839).astype(np.float32);a=cv2.remap(img,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);Image.fromarray(a[...,::-1]).save(R/f'original-corridor-{row}-native-holdout-source-private.jpg',quality=96,subsampling=0);del img
 print(row,'native withheld source crop',flush=True)
