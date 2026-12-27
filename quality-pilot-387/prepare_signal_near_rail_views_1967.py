"""Calibrated native near-field railing views, separate from the distant skyline.
Training rows 63,65,67,69,71. Predeclared whole-photo reference rows 64,66,70
are not used for near-field fitting. Capture eye height is actual survey pose,
not a claimed walking eye-height photo.
"""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(4)
J=Path('journey-expansion-1493');O=J/'signal-near-rail-1967';O.mkdir(exist_ok=True)
cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cal['C'],cal['R'];A=np.load(J/'signal-east-multiview-1958/east-training-triangulation-private.npz')['A']
f=A[2].copy();f=f*np.cos(np.deg2rad(30))+np.array([0,-1,0])*np.sin(np.deg2rad(30));f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
W,H,F=1600,1000,850.;cx,cy=W/2,H/2
xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F);dirs=f+xx[...,None]*r+yy[...,None]*u;dirs/=np.linalg.norm(dirs,axis=2)[...,None]
train=[63,65,67,69,71];reserve=[64,66,70]
for i in train+reserve:
 p=J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg";im=cv2.imread(str(p));assert im is not None,i
 loc=dirs@R[i];a=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));x=((a/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);y=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32)
 out=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(O/f'rail-view{i}-private.jpg'),out,[cv2.IMWRITE_JPEG_QUALITY,96])
np.savez_compressed(O/'rail-calibrated-views-private.npz',cameraCenters=C,frame=np.stack([r,-u,f]),K=np.array([[F,0,cx],[0,F,cy],[0,0,1.]]))
(O/'rail-view-plan-public.json').write_text(json.dumps({'trainingRows':train,'reserveRows':reserve,'nativeCropSize':[W,H],'focalPixels':F,'lookDownDegrees':30,'limits':'Separate near-field native crop calibration; actual survey optical camera pose. No held-out image used for fitting.'},indent=2))
