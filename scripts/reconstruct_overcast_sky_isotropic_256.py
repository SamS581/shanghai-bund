"""Public training-only overcast day sky, angularly calibrated from the actual
daylight sequence. Observed angular pixels are directly sampled. Unseen sky
is an explicit low-frequency cloud extrapolation using the same real texture.
No heldout pixels enter any synthesis."""
import json,cv2,numpy as np
from PIL import Image
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt, gaussian_filter
cv2.setNumThreads(1)
root=Path('daytime-prepared/day');m=json.load(open(root/'manifest.json'));G=np.asarray(json.load(open('bund-progress/data/reconstruction/photoreal-daylight-and-rigid-georef.json'))['rigidAlignment']['results']['day']['worldFromRelativeModel']);W,H=2048,1024;fx=610.9115699039;px=767.5;py=575.5;iw,ih=1536,1152
U,V=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);az=2*np.pi*U;el=(.5-V)*np.pi;ray=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1).astype(np.float32)
def coords(q):
 Q=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@G.T
 cr=ray@Q.T;z=cr[...,2];u=(fx*cr[...,0]/np.maximum(z,.001)+px).astype(np.float32);v=(fx*cr[...,1]/np.maximum(z,.001)+py).astype(np.float32)
 ok=(z>.05)&(u>8)&(u<iw-9)&(v>6)&(v<ih*.25)&(ray[...,1]>.05)
 return u,v,ok
# Choose most central 5 observations to prevent averaging different clouds too broadly.
K=5;score=np.full((H,W,K),np.inf,np.float32);rgb=np.zeros((H,W,K,3),np.uint8)
for i,q in enumerate(x for x in m['views'] if x['role']=='train'):
 im=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'));u,v,ok=coords(q);v0=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);col=v0.astype(np.float32)/255;good=(col.mean(-1)>.62)&((col.max(-1)-col.min(-1))<.13)&(col[...,2]>col[...,0]-.035);ok&=good;distance=(u-px)**2/(iw*.5)**2+(v-ih*.125)**2/(ih*.125)**2;ix=np.argmax(score,axis=-1);yy,xx=np.indices((H,W));accept=ok&(distance<score[yy,xx,ix]);score[yy[accept],xx[accept],ix[accept]]=distance[accept];rgb[yy[accept],xx[accept],ix[accept]]=v0[accept]
count=np.isfinite(score).sum(-1);valid=count>=2;med=np.ma.median(np.ma.array(rgb.astype(np.float32),mask=np.broadcast_to(~np.isfinite(score)[...,None],rgb.shape)),axis=2).filled(0);print('observed pixels',int(valid.sum()),flush=True)
# Build smooth low frequency azimuth/elevation brightness from training sky data.
r=ray[valid];y=med[valid]/255;X=np.c_[np.ones(len(r)),r[:,1],r[:,1]**2,r[:,0]*(1-r[:,1]),r[:,2]*(1-r[:,1])];C=np.linalg.solve(X.T@X+np.diag([.001,300,800,3500,3500]),X.T@y);allX=np.stack([np.ones((H,W)),np.maximum(ray[...,1],0),np.maximum(ray[...,1],0)**2,ray[...,0]*(1-np.maximum(ray[...,1],0)),ray[...,2]*(1-np.maximum(ray[...,1],0))],-1);trend=np.clip(allX@C,.54,.98)
# Unknown spherical cloud detail uses actual square cloud residual crops,
# isotropically sampled in 3D with triplanar weights. This avoids stretching
# a very wide, short camera strip vertically near the horizon or zenith.
q=next(x for x in m['views'] if x['photoId']=='1046842177306845' and x['role']=='train');im=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255
patches=[]
for x0 in [170,480,800,1130]:
 patch=im[25:225,x0:x0+200];patch=patch-cv2.GaussianBlur(patch,(0,0),35);patch=np.clip(patch,-.065,.065);patches.append(patch)
rng=np.random.default_rng(256);detail=np.zeros((H,W,3),np.float32);ws=np.zeros((H,W),np.float32)
for axis in range(3):
 ij=[j for j in range(3) if j!=axis];a0,b0=ray[...,ij[0]],ray[...,ij[1]];angle=(axis+1)*.71;wa=np.cos(angle)*a0-np.sin(angle)*b0;wb=np.sin(angle)*a0+np.cos(angle)*b0
 # A square source patch spans roughly 17 degrees; uniform angular scale
 # in tangent neighborhoods rather than equirectangular row scaling.
 u=(np.abs((wa*2.7+axis*.39)%2-1)*199).astype(np.float32);v=(np.abs((wb*2.7+.45*axis)%2-1)*199).astype(np.float32);tex=cv2.remap(patches[axis],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 weight=np.abs(ray[...,axis])**4;detail+=tex*weight[...,None];ws+=weight
detail/=np.maximum(ws[...,None],1e-5);inferred=np.clip(trend+detail*.80,.47,1)
# Reach beyond captured angular region by smoothly fading observed pixels, not stretching actual architecture.
safe=valid&(np.mean(abs(med/255-trend),axis=-1)<.085);safe=cv2.erode(np.uint8(safe),np.ones((5,5),np.uint8))>0;dist=distance_transform_edt(safe);blend=np.clip(dist/12,0,1);blend=blend*blend*(3-2*blend);out=np.clip(med/255*blend[...,None]+inferred*(1-blend[...,None]),0,1)
out[ray[...,1]<0]=trend[ray[...,1]<0];dest=Path('overcast-sky-256-isotropic');dest.mkdir(exist_ok=True);Image.fromarray(np.uint8(out*255+.5)).save(dest/'overcast-sky.png',compress_level=4)
base=np.asarray(Image.open('release230/Full-scene/owner-day-sky.png').convert('RGB'),np.float32)/255;rows=[]
for q in [x for x in m['views'] if x['role']=='holdout']:
 Q=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@G.T;xx,yy=np.meshgrid(np.arange(8,iw-8,4),np.arange(8,int(ih*.25),4));d=np.stack([(xx-px)/fx,(yy-py)/fx,np.ones_like(xx)],-1)@Q;d/=np.linalg.norm(d,axis=-1,keepdims=True);target=np.asarray(Image.open(root/'holdout/images'/q['name']).convert('RGB'),np.float32)[yy,xx]/255;uu=np.arctan2(d[...,0],-d[...,2])%(2*np.pi)/(2*np.pi);vv=.5-np.arcsin(d[...,1])/np.pi
 def sample(im):return cv2.remap(im,(uu*im.shape[1]-.5).astype(np.float32),(vv*im.shape[0]-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 pred=sample(out.astype(np.float32));prior=sample(base);mask=(d[...,1]>.05)&(target.mean(-1)>.62)&((target.max(-1)-target.min(-1))<.13)&(target[...,2]>target[...,0]-.035);rows.append({'id':q['photoId'],'skySamples':int(mask.sum()),'priorMAE':float(abs(prior-target)[mask].mean()),'candidateMAE':float(abs(pred-target)[mask].mean())})
r={'source':'filipb, Mapillary CC BY-SA 4.0 calibrated overcast daytime training sequence','observedSkyPixels':int(valid.sum()),'totalSkyPixels':int((ray[...,1]>0).sum()),'holdout':rows,'limits':'Sky directions observed in east-facing top image quarter. Unseen directions use isotropic triplanar actual cloud residuals and below horizon fitted radiance, not a full sky survey. The public overcast capture differs from owner clear sky.'};json.dump(r,open(dest/'report.json','w'),indent=2);print('holdouts',rows,flush=True)
