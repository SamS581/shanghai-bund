"""Exact source-camera held-out evaluation in a region projected from
training-only confirmed canopy voxels. No holdout used in geometry fit."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');H=np.load(R/'northern-stereo-main-cluster-private.npz')['voxels'];W=H[:,[0,2,1]].copy();W[:,1]*=-1
def rgb(p):return np.asarray(Image.open(p).convert('RGB').resize((330,248)),np.float32)/255
records={}
for i in (0,2):
 src=rgb(R/f'nearby-night-neighbor-dusk-original-compass-ultrawide-{i}-private.jpg');M=json.loads((R/f'nearby-dusk-exact-source-{i}-camera-private.json').read_text());C=np.array(M['cameraXYZ']);B=Rotation.from_euler('xyz',M['rotation']).as_matrix()
 cam=(W-C)@B;f=M['lensMm']*330/36;uv=np.c_[cam[:,0]/(-cam[:,2])*f+165,-cam[:,1]/(-cam[:,2])*f+124];m=(cam[:,2]<-1)&(uv[:,0]>=0)&(uv[:,0]<330)&(uv[:,1]>=0)&(uv[:,1]<248);mask=np.zeros((248,330),np.uint8)
 ix=np.rint(uv[m]).astype(int);ix[:,0]=np.clip(ix[:,0],0,329);ix[:,1]=np.clip(ix[:,1],0,247);mask[ix[:,1],ix[:,0]]=1;mask=cv2.dilate(mask,np.ones((9,9),np.uint8));mask=mask>0
 r,g,b=src.transpose(2,0,1);lum=src@np.array([.2126,.7152,.0722]);green=mask&(g>r*.86)&(g>b*1.075)&(lum<.43)&(lum>.015)
 row={'projectedPixels':int(mask.sum()),'sourceFoliagePixels':int(green.sum())}
 for v,suf in [('prior','-canopy-strict-trial'),('candidate','-stereo-cluster-trial')]:
  p=R/f'nearby-dusk-exact-source-{i}{suf}-private.png'
  if not p.exists():continue
  im=rgb(p);r0=im[mask];g0=im[green];row[v]={'wholeRegionError':float(np.mean(np.abs(r0-src[mask])))if len(r0)else None,'foliageRegionError':float(np.mean(np.abs(g0-src[green])))if len(g0)else None}
 records[str(i)]=row
print(records)
(R/'northern-stereo-cluster-reserve-public.json').write_text(json.dumps({'limits':'Source-independent projected training-only local canopy region in exact held-out dusk views. No measured individual branch or root.','views':records},indent=2))
