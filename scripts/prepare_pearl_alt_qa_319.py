"""Independent public whole-photo alternate-light comparisons. Camera pose
fixed from earlier calibration, no landmark refit to holdout photos.
Choose highest predeclared projected tower coverage only, not image error."""
import json,ctypes
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);out=Path('pearl-qa-319-alt-private');out.mkdir(exist_ok=True);D=np.load('pearl-313/pearl-model.npz');P=D['vertices'];F=np.ascontiguousarray(D['triangles'],'u4');RGB=np.ones_like(P)
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
S=384;fov=42.;f=S/2/np.tan(np.radians(fov/2));V,U=np.mgrid[0:S,0:S].astype('f4');rows=[]
for mode,root in [('day',Path('daypearl-holdout-private')),('night',Path('alt-holdout-private/night'))]:
 m=json.load(open(root/'manifest.json'));rank=[]
 for q in m['views']:
  if q['role']!='holdout' or q.get('provenance')=='owner':continue
  C=np.array(q['cameraWorldM']);tar=np.array([883.49,250.,-251.7]);fwd=tar-C;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fwd);R=np.stack([right,-up,fwd]);quat=Rotation.from_matrix(R).as_quat();ray=np.stack([(U+.5-S/2)/f,(V+.5-S/2)/f,np.ones_like(U)],-1)@R
  R0=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();v=ray@R0.T;K=np.array(q.get('K',[[625.6730469091,0,767.5],[0,625.6730469091,575.5],[0,0,1]]));u=(v[...,0]/v[...,2]*K[0,0]+K[0,2]).astype('f4');y=(v[...,1]/v[...,2]*K[1,1]+K[1,2]).astype('f4')
  I=np.asarray(Image.open(root/'holdout/images'/q['name']).convert('RGB'));H,W=I.shape[:2];valid=(u>=0)&(u<W)&(y>=0)&(y<H)&(v[...,2]>0);ref=cv2.remap(I,u,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  pc=(P-C)@R.T;z=pc[:,2];pr=np.ascontiguousarray(np.column_stack([pc[:,:2]/z[:,None]*f+S/2-.5,z]),'f4');depth=np.full((S,S),np.inf,'f4');rend=np.zeros((S,S,3),'f4');lib.render_color(pr.ctypes.data,RGB.ctypes.data,F.ctypes.data,len(F),S,S,depth.ctypes.data,rend.ctypes.data);mask=np.isfinite(depth)&valid;score=int(mask.sum());rank.append((score,q,C,quat,ref,mask,valid))
 rank.sort(key=lambda x:x[0],reverse=True)
 for j,(score,q,C,quat,ref,mask,valid) in enumerate(rank[:2]):
  label=f'{mode}-public-{j}';r={'label':label,'mode':mode,'view':{'name':label,'cameraWorldM':C.tolist(),'quatWXYZ':quat[[3,0,1,2]].tolist()},'fov':fov};rows.append(r);(out/(label+'.json')).write_text(json.dumps([r]));Image.fromarray(ref).save(out/(label+'-ref.png'));Image.fromarray(np.uint8(mask)*255).save(out/(label+'-mask.png'));Image.fromarray(np.uint8(valid)*255).save(out/(label+'-valid.png'));print(label,score,flush=True)
(out/'cases.json').write_text(json.dumps(rows,indent=2))
