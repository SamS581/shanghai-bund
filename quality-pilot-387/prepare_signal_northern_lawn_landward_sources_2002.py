"""Native landward views of the actual lawn and seating border from the
same calibrated panorama set. Training and whole-photo reserves separated.
No new camera fit or external image."""
from pathlib import Path
import numpy as np,cv2,json
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());G=np.load(R/'northern-lawn-fixed-height-support-private.npz');N=G['N'];rows=[49,50,51,54,55,56,52,53]
w,h=1500,1125;f=750.;K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);rays=np.stack([(u-w/2)/f,(v-h/2)/f,np.ones_like(u)],-1)
z=np.array([N[0]*np.cos(np.deg2rad(17)),-np.sin(np.deg2rad(17)),N[1]*np.cos(np.deg2rad(17))]);z/=np.linalg.norm(z);x=np.cross(z,[0,1,0]);x/=np.linalg.norm(x);y=np.cross(z,x);A=np.stack([x,y,z]);dd=rays@A;dd/=np.linalg.norm(dd,axis=-1,keepdims=True)
for i in rows:
 loc=dd@Q['R'][i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);part='reserve'if i in [52,53]else'training';cv2.imwrite(str(R/f'northern-lawn-landward-{part}{i}-private.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,95])
np.savez_compressed(R/'northern-lawn-landward-calibration-private.npz',C=C,A=A,K=K,training=np.array([49,50,51,54,55,56]),reserves=np.array([52,53]));print('Calibrated landward native cuts',len(rows))
