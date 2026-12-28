"""Additional held-out whole panorama (row 52), fixed western orientation.
Training-projected canopy region only, no source colors used in 3D fit."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.spatial.transform import Rotation
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');H=np.load(R/'northern-stereo-main-cluster-private.npz')['voxels'];W=H[:,[0,2,1]].copy();W[:,1]*=-1
def rgb(p):return np.asarray(Image.open(p).convert('RGB').resize((330,248)),np.float32)/255
src=rgb(R/'northern-canopy-reserve-west52-private.jpg');M=json.loads((R/'northern-canopy-reserve-west52-prior-camera-private.json').read_text());cam=(W-np.array(M['cameraXYZ']))@Rotation.from_euler('xyz',M['rotation']).as_matrix();f=M['lensMm']*330/36;uv=np.c_[cam[:,0]/(-cam[:,2])*f+165,-cam[:,1]/(-cam[:,2])*f+124];valid=(cam[:,2]<-1)&(uv[:,0]>=0)&(uv[:,0]<330)&(uv[:,1]>=0)&(uv[:,1]<248);mask=np.zeros((248,330),np.uint8);ix=np.rint(uv[valid]).astype(int);ix[:,0]=np.clip(ix[:,0],0,329);ix[:,1]=np.clip(ix[:,1],0,247);mask[ix[:,1],ix[:,0]]=1;mask=cv2.dilate(mask,np.ones((9,9),np.uint8))>0
r,g,b=src.transpose(2,0,1);l=src@np.array([.2126,.7152,.0722]);green=mask&(g>r*.86)&(g>b*1.075)&(l<.43)&(l>.015);rep={'projectedPixels':int(mask.sum()),'sourceFoliagePixels':int(green.sum())}
for v in ('prior','candidate'):
 p=R/f'northern-canopy-reserve-west52-{v}-private.png'
 if not p.exists():continue
 im=rgb(p);rep[v]={'wholeRegionError':float(np.mean(np.abs(im[mask]-src[mask])))if mask.any() else None,'foliageRegionError':float(np.mean(np.abs(im[green]-src[green])))if green.any() else None}
(R/'northern-stereo-cluster-reserve-west52-public.json').write_text(json.dumps({'limits':'Independent row52 using fixed western orientation; region predicted by training-only volume.','result':rep},indent=2));print(rep)
