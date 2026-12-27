"""Reproject held-out current original panorama at frozen camera pose.
No source colors feed the fit or renderer, verification only."""
from pathlib import Path
import json,cv2,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');R=Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));rows=json.load(open(O/'hotel-wall-reserve-camera-private.json'))
for i in [64,66,85]:
 q=rows[str(i)];K=np.array(q['K']);A=np.array(q['frame']);width,height=q['width'],q['height'];u,v=np.meshgrid(np.arange(width)+.5,np.arange(height)+.5);d=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],-1)@A;d/=np.linalg.norm(d,axis=-1,keepdims=True);loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'hotel-reserve{i}-raw-projected-private.png'),img)
 print('reserve',i,img.shape,flush=True)
