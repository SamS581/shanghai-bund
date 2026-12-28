"""Source-facing visual-only lower cabin side appearance. Test corroborated
photographic color on the approximate fitted static boat shell. No functional
vessel systems, navigable interior or private source output publication."""
import numpy as np,json,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'moored-vessel-south-native-source-camera-private.json'))};D=json.load(open(R/'moored-vessel-south-front-landmark-fit-private.json'));s=np.array(D['roundCenter']['point']);b=np.array(D['bowTip']['point']);diff=(b-s)[[0,2]];theta=np.arctan2(diff[1],diff[0])+np.arcsin(3.575/np.linalg.norm(diff));A=np.array([np.cos(theta),np.sin(theta)]);N=np.array([-A[1],A[0]]);O=s[[0,2]]-3.575*N;L=22.;H=2.65;Nw,Nh=880,106;x=(np.arange(Nw)+.5)/Nw*L-1.6;y=-6.46-(np.arange(Nh)+.5)/Nh*H;XX,YY=np.meshgrid(x,y);xy=O+XX[...,None]*A+2.79*N;P=np.stack([xy[...,0],YY,xy[...,1]],-1);images=[];depths=[]
for i in (78,80,82,87):
 c=cs[i];assert c['part']=='training';im=np.asarray(Image.open(R/f'moored-vessel-south-native-source-training{i}-private.jpg').convert('RGB')).astype(np.float32)/255;v=(P-C[i])@np.array(c['cameraFrame']).T;uv=np.array(c['principal'])+c['focalPx']*v[...,:2]/v[...,2,None];p=np.stack([map_coordinates(im[:,:,k],[uv[...,1],uv[...,0]],order=1,mode='nearest')for k in range(3)],-1);valid=(v[...,2]>5)&(uv[...,0]>10)&(uv[...,0]<1390)&(uv[...,1]>10)&(uv[...,1]<840)&(YY>-8.65)&(XX<20.4);images.append(np.where(valid[...,None],p,np.nan));depths.append(v[...,2])
A1=np.stack(images);count=np.isfinite(A1[...,0]).sum(0)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(A1,axis=0);de=np.sqrt(np.nanmean((A1-med)**2,-1));good=(count>=3)&(np.sum(np.isfinite(de)&(de<.08),axis=0)>=3)
# Remove isolated high-frequency disagreement and bound texture to shared visible
# top cabin surfaces; dark lower occluded canopy regions remain unobserved.
good=binary_erosion(good,iterations=1);assert good.sum()>1200;col=np.nanmedian(med[good],axis=0);tex=np.broadcast_to(col,(Nh,Nw,3)).copy();tex[good]=med[good];mask=np.clip(gaussian_filter(good.astype(float),.8),0,1)*good;Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/'moored-vessel-cabin-source-atlas-private.png');Image.fromarray(np.uint8(mask*255)).save(R/'moored-vessel-cabin-source-mask-private.png');print(dict(trainingViews=4,supportedTexels=int(good.sum()),totalTexels=Nh*Nw,coverage=float(good.mean()),fallbackColor=col.tolist()),flush=True)
