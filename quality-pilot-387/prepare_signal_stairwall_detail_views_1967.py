"""Native calibrated views aimed at actual stairwell detail, training-only.
Separate complete near-field reserves64/66/70 remain untouched for validation."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(4)
J=Path('journey-expansion-1493');O=J/'signal-near-rail-1967';O.mkdir(exist_ok=True);cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cal['C'],cal['R'];A=np.load(J/'signal-east-multiview-1958/east-training-triangulation-private.npz')['A']
W,H,F=1800,1200,950.;cx,cy=W/2,H/2
xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F);frames={}
for i,yaw in [(62,38),(63,35),(65,0),(67,-25),(68,-42),(69,-50)]:
 a=np.deg2rad(yaw);pitch=np.deg2rad(30);f=A[2]*np.cos(a)+A[0]*np.sin(a);f=f*np.cos(pitch)+np.array([0,-1,0])*np.sin(pitch);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
 dirs=f+xx[...,None]*r+yy[...,None]*u;dirs/=np.linalg.norm(dirs,axis=2)[...,None]
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 loc=dirs@R[i];t=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));x=((t/(2*np.pi)+.5)*im.shape[1]-.5).astype('float32');y=((.5-e/np.pi)*im.shape[0]-.5).astype('float32')
 v=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'wall-view{i}-private.jpg'),v,[cv2.IMWRITE_JPEG_QUALITY,96]);frames[str(i)]={'C':C[i].tolist(),'frame':np.stack([r,-u,f]).tolist(),'W':W,'H':H,'F':F}
(O/'wall-detail-camera-frames-private.json').write_text(json.dumps(frames))
(O/'wall-detail-plan-public.json').write_text(json.dumps({'trainingRows':[62,63,65,67,68,69],'reservedRows':[64,66,70],'limits':'User-supplied authorized original panorama-derived native calibrated training views. Separate near-field object target; none of reserve rows used for wall fitting.'},indent=2))
