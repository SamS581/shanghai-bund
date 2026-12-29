"""Generate deterministic training-only sky/building ray tests in the
calibrated forward crop. Erode semantic boundaries; no holdout used for fit."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);out=[]
for q in C:
 row=q['row'];p=P[row];assert q['part']==p['role']=='train';M=np.asarray(q['cameraFrame'],np.float32);W,H=q['resolution'];gx,gy=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{p['id']}-labels.png"))));h,w=L.shape;sem=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)];sky=binary_erosion(sem==10,iterations=7);building=binary_erosion(np.isin(sem,[2,6]),iterations=3)
 Y,X=np.meshgrid(np.arange(12,435,14),np.arange(12,1090,14),indexing='ij')
 for kind,mask in [('sky',sky),('building',building)]:
  good=mask[Y,X];pixels=np.c_[X[good],Y[good]];dirs=dr[Y[good],X[good]]@B.T;origin=B@np.asarray(q['cameraLocalM']);out.append(dict(row=row,kind=kind,origin=origin.tolist(),pixels=pixels.tolist(),directions=dirs.tolist()))
(R/'original-corridor-sixth-forward-sky-ray-tests-private.json').write_text(json.dumps(out,separators=(',',':')));print('views',len(C),'sky tests',sum(len(q['pixels'])for q in out if q['kind']=='sky'),'building tests',sum(len(q['pixels'])for q in out if q['kind']=='building'))
