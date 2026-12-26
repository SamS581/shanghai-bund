"""Prepare one deliberately heldout recent 2026 street photo as undistorted
appearance reference. Camera registered only from source roof/edge controls.
Mask strictly excludes foreground building, trees, road, extreme backlit sky.
No reference pixels used to generate the facade textures."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
p=Path('quality-pilot-387/north-context-mapillary-1214/aia-raffles-day-1287');d=p/'day-actual-ref-1295';d.mkdir(exist_ok=True);q=next(z for z in json.load(open(p/'registration-1290-private.json')) if z['role']=='holdout');assert q['accepted'];W,H=1024,768
im=np.asarray(Image.open(p/(q['id']+'.jpg')).convert('RGB').resize((W,H),Image.Resampling.LANCZOS));f,k1,k2=q['cameraParameters'];F=f*W;K=np.array([[F,0,W/2],[0,F,H/2],[0,0,1.]])
mx,my=cv2.initUndistortRectifyMap(K,np.array([k1,k2,0,0,0]),np.eye(3),K,(W,H),cv2.CV_32FC1);out=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);Image.fromarray(out).save(d/'ref-undistorted.png')
polys={'east':[[343,4],[449,4],[450,90],[392,95],[390,140],[351,140]],'west':[[488,15],[569,20],[568,183],[550,218],[492,218]]}
for k,pts in polys.items():
 m=np.zeros((H,W),'u1');cv2.fillPoly(m,[np.asarray(pts,'i4')],255);m=cv2.remap(m,mx,my,cv2.INTER_NEAREST);Image.fromarray(m).save(d/(k+'-visible-mask.png'))
(d/'view-private.json').write_text(json.dumps({'id':q['id'],'cameraWorldM':q['cameraWorldM'],'R':q['R'],'F':F,'shape':[H,W],'limits':'Source registered by silhouette controls only. Held-out colors and manually excluded occluders never used in material fit.'},indent=2))
