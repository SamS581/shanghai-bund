"""Prepare independent closer original-panorama camera views of existing
hotel wall quads. These whole photographs are completely excluded from
new atlas fit. Camera orientations based on physical wall center only."""
from pathlib import Path
import json,numpy as np,cv2
cv2.setNumThreads(2);J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));local=np.load(O/'local-canopy-calibrated-private.npz');W,H,F=1800,1200,890.;target=np.array([205.,48.5,666.])
rows={}
for i in [64,66,85]:
 if i in [64,66]:A=local['frame'];K=local['K'];name=f'local-canopy-source{i}-private.jpg'
 else:
  f=(target-C[i]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);A=np.stack([r,-u,f]);K=np.array([[F,0,W/2],[0,F,H/2],[0,0,1]])
  xx,yy=np.meshgrid((np.arange(W)+.5-W/2)/F,(np.arange(H)+.5-H/2)/F);d=f+xx[...,None]*r-yy[...,None]*u;d/=np.linalg.norm(d,axis=2)[...,None];loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));x=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);y=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);name=f'hotel-wall-reserve{i}-source-private.jpg';cv2.imwrite(str(O/name),img,[cv2.IMWRITE_JPEG_QUALITY,96])
 rows[i]={'centerMap':C[i].tolist(),'frame':A.tolist(),'K':K.tolist(),'width':W,'height':H,'sourceFile':name}
(O/'hotel-wall-reserve-camera-private.json').write_text(json.dumps(rows,indent=2))
print('Prepared reserved rows',list(rows))
