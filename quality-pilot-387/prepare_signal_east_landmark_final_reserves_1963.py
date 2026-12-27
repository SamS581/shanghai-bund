"""Predeclared additional complete photo holdouts for any selected object subset.
These rows were not used in the new depth, planes, masks or earlier reserve tests.
Do not inspect until the candidate subset is fixed; no source pixels leave owner archive.
"""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(4)
J=Path('journey-expansion-1493');O=J/'signal-east-multiview-1958';c=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));R=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['R'];A=np.load(O/'east-training-triangulation-private.npz')['A'];r,u,f=A[0],-A[1],A[2]
W,H,F=2400,1400,1350.;cx,cy=W/2,H*.78
xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F);v=f+xx[...,None]*r+yy[...,None]*u;v/=np.linalg.norm(v,axis=2)[...,None]
rows=[52,64,70,82]
for i in rows:
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{c[i]['id']}.jpg"));assert im is not None
 L=v@R[i];a=np.arctan2(-L[...,0],L[...,2]);e=np.arcsin(np.clip(L[...,1],-1,1))
 X=((a/(2*np.pi)+.5)*im.shape[1]-.5).astype('float32');Y=((.5-e/np.pi)*im.shape[0]-.5).astype('float32')
 cv2.imwrite(str(O/f'view{i:02d}-private.jpg'),cv2.remap(im,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP),[cv2.IMWRITE_JPEG_QUALITY,96])
(O/'east-landmark-final-reserve-plan-public.json').write_text(json.dumps({'predeclaredReserveRows':rows,'trainingRows':[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88],'priorTestRows':[45,60,73,85],'limits':'Additional camera rows excluded from all new candidate fitting; do not inspect them until subset chosen. Earlier historical scene may have used these photos.'},indent=2))
