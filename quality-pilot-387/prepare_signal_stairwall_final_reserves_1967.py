"""Whole-photo near-field reserves aimed at a fixed training-derived wall
target, withheld during plane and fixture fitting. No image content used to
choose camera orientation."""
import cv2,numpy as np,json
from pathlib import Path
cv2.setNumThreads(4)
J=Path('journey-expansion-1493');O=J/'signal-near-rail-1967';cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cal['C'],cal['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
objects=json.load(open(O/'stairwall-rectified-fixtures-private.json'));P=np.concatenate([np.array(x['worldCorners'])for x in objects.values()if x['acceptedForTrial']]);target=np.mean(P,axis=0)
W,H,F=1800,1200,950.;cx,cy=W/2,H/2;xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F);frames={}
for i in [64,66,70]:
 f=target-C[i];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);dirs=f+xx[...,None]*r+yy[...,None]*u;dirs/=np.linalg.norm(dirs,axis=2)[...,None]
 im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
 loc=dirs@R[i];th=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));x=((th/(2*np.pi)+.5)*im.shape[1]-.5).astype('float32');y=((.5-e/np.pi)*im.shape[0]-.5).astype('float32')
 cv2.imwrite(str(O/f'wall-reserve{i}-private.jpg'),cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP),[cv2.IMWRITE_JPEG_QUALITY,96])
 frames[str(i)]={'C':C[i].tolist(),'target':target.tolist(),'frame':np.stack([r,-u,f]).tolist(),'W':W,'H':H,'F':F}
(O/'wall-reserve-camera-frames-private.json').write_text(json.dumps(frames,indent=2));(O/'wall-final-reserve-plan-public.json').write_text(json.dumps({'rows':[64,66,70],'fixedTargetWorld':target.tolist(),'nativeSize':[W,H],'focalPixels':F,'limits':'Camera orientation chosen from frozen 3D training object center, not reserve imagery. Actual reserve camera original pose. Some fixtures may be occluded in a reserve.'},indent=2))
