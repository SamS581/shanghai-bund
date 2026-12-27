"""Native calibrated tree/context crops from existing licensed shore
panoramas. Separate whole-photo reserves remain outside fitting."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(2);J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cal['C'],cal['R'];axis=np.load(O/'stairwell-local-platform-private.npz')['along'];norm=np.load(O/'stairwell-local-platform-private.npz')['normal']
W,H,F=1800,1200,890.;cx,cy=W/2,H/2
f=axis*.88-norm*.48;f[1]=-.08;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F);dirs=f+xx[...,None]*r+yy[...,None]*u;dirs/=np.linalg.norm(dirs,axis=2)[...,None]
train=[62,63,65,67,68,69];reserve=[64,66,70]
for i in train+reserve:
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 loc=dirs@R[i];t=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));x=((t/(2*np.pi)+.5)*im.shape[1]-.5).astype('float32');y=((.5-e/np.pi)*im.shape[0]-.5).astype('float32')
 v=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'local-canopy-source{i}-private.jpg'),v,[cv2.IMWRITE_JPEG_QUALITY,96])
np.savez_compressed(O/'local-canopy-calibrated-private.npz',C=C,frame=np.stack([r,-u,f]),K=np.array([[F,0,cx],[0,F,cy],[0,0,1.]]))
(O/'local-canopy-source-plan-public.json').write_text(json.dumps({'trainingRows':train,'reserveRows':reserve,'nativeDimensions':[W,H],'focalPixels':F,'limits':'Actual panorama-derived native calibrated along-shore view; separate entire source panoramas retained for independent checks. Optical survey height not claimed to be 1.65m.'},indent=2))
