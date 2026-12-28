"""Source training panorama cuts for a conservative canopy height audit.
Rows 52 and 53 are excluded from any clipping rule; only actual geometry
and fixed calibrated source directions are used."""
from pathlib import Path
import cv2,numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());a=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'][0];m=next(x['metadata']for x in json.loads((J/'signal-day-night-source-audit-1689/acquired-lighting-private/api-acquisition-private.json').read_text())['verified'] if x['file']==a['file'])
rot=cv2.Rodrigues(np.array(a['computedRotation'],float))[0];delta=np.deg2rad((m['computed_compass_angle']-m['compass_angle']+180)%360-180+8);turn=np.array([[np.cos(delta),-np.sin(delta),0],[np.sin(delta),np.cos(delta),0],[0,0,1]]);A=(rot@turn.T)[:,[0,2,1]].copy();A[:,2]*=-1
w,h=1300,976;f=14/36*w;K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);d=np.stack([(u-w/2)/f,(v-h/2)/f,np.ones_like(u)],-1)@A;d/=np.linalg.norm(d,axis=-1,keepdims=True)
rows=[49,50,51,54,55,56];assert not set(rows)&{52,53}
for i in rows:
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg"));assert im is not None
 ll=d@q['R'][i];theta=np.arctan2(-ll[...,0],ll[...,2]);e=np.arcsin(np.clip(ll[...,1],-1,1));xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);out=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 cv2.imwrite(str(R/f'northern-canopy-training{i}-private.jpg'),out,[cv2.IMWRITE_JPEG_QUALITY,95])
np.savez_compressed(R/'northern-canopy-training-cameras-private.npz',C=q['C'],A=A,K=K,rows=rows)
