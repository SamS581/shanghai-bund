"""Independent panoramic source cuts from nearest dusk cameras, using the
new night source camera direction only for orientation (not photometry)."""
from pathlib import Path
import cv2,numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());D=json.loads((O/'nearby-night-geographic-priors-private.json').read_text())['anchors']
w,h=1300,976;f=14/36*w;u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);loc=np.stack([(u-w/2)/f,(v-h/2)/f,np.ones_like(u)],-1)
for j in [0,2,5]:
 a=D[j];i=a['nearestDuskIndex'];im=cv2.imread(str(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg"))
 if im is None:continue
 rot=cv2.Rodrigues(np.array(a['computedRotation'],float))[0];enu=loc@rot; rec=next(x for x in json.loads((J/'signal-day-night-source-audit-1689/acquired-lighting-private/api-acquisition-private.json').read_text())['verified'] if x['file']==a['file']); m=rec['metadata']; delta=np.deg2rad((m["computed_compass_angle"]-m["compass_angle"]+180)%360-180+8); turn=np.array([[np.cos(delta),-np.sin(delta),0],[np.sin(delta),np.cos(delta),0],[0,0,1]]);enu=enu@turn.T;world=enu[...,[0,2,1]].copy();world[...,2]*=-1;world/=np.linalg.norm(world,axis=-1,keepdims=True);ll=world@q['R'][i];theta=np.arctan2(-ll[...,0],ll[...,2]);e=np.arcsin(np.clip(ll[...,1],-1,1));xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32)
 out=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'nearby-night-neighbor-dusk-original-compass-ultrawide-{j}-private.jpg'),out,[cv2.IMWRITE_JPEG_QUALITY,95])
 print('source cut',j,'nearest dusk row',i,out.shape)
