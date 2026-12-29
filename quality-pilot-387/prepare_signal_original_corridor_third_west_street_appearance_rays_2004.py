"""Sample private training-only rays labeled road/sidewalk farther scene appearance.
Used to determine what mapped facade surfaces are actually visible before
attempting texture transfer. All whole-photo holdouts excluded."""
import json,numpy as np,zipfile,io
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-third-light-reference-cameras-private.json'));Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);out=[]
for c in C:
 i=c['row'];p=P[i];assert p['role']=='train' and c['part']=='train';w,h=c['resolution'];x,y=np.meshgrid(np.arange(2,w,4),np.arange(2,h,4));l=np.stack([(x-c['principal'][0])/c['focalPx'],(y-c['principal'][1])/c['focalPx'],np.ones_like(x)],-1)@np.asarray(c['cameraFrame']);l/=np.linalg.norm(l,axis=-1,keepdims=True);ray=l@np.asarray(p['rotationCameraToWorld']);theta=np.arctan2(-ray[...,0],ray[...,2]);e=np.arcsin(np.clip(ray[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));lh,lw=L.shape;lab=L[np.clip((.5-e/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)];m=np.isin(lab,(0,1))&(y>h*.19)&(y<h*.74);dirs=l[m]@B.T; rgb=np.asarray(Image.open(R/f'original-corridor-third-west-{i}-train-source-private.jpg').convert('RGB'))[y[m],x[m]]
 out.append(dict(row=i,origin=(B@np.array(c['cameraLocalM'])).tolist(),directions=dirs.tolist(),rgb=rgb.tolist(),labels=lab[m].tolist()))
(R/'original-corridor-third-west-street-appearance-rays-private.json').write_text(json.dumps(out,separators=(',',':')));print('training cameras',len(out),'source-labeled rays',sum(len(q['directions'])for q in out))
