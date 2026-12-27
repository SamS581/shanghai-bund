"""Create calibrated training-only perspective source frames for lower plaza.
This preserves the frozen reserve set; no reserved image participates."""
from pathlib import Path
import json,cv2,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');R=Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));q=json.load(open(O/'hotel-wall-reserve-camera-private.json'))['64'];K=np.array(q['K']);A=np.array(q['frame']);w,h=1800,1200
u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);d=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],-1)@A;d/=np.linalg.norm(d,axis=-1,keepdims=True)
training=[62,63,65,67,68,69,71,73,74]
reserves={64,66,70,80,85,88};assert not set(training)&reserves
for i in training:
 loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'lower-plaza-training{i}-native-private.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,95]);print('training',i,flush=True)
