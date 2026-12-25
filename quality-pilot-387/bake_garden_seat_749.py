"""Bake actual training-only low masonry color, on a shared solid seat
front/top surface. Color samples pass semantic, depth and camera-angle
gates. Independently supported texels only; holes alpha=0."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387');out=p/'central-garden-747';D=np.load(out/'seat-profile-748-private.npz');prof=D['profile'];width=float(D['width']);step=.025;z0,z1=prof[0,0],prof[-1,0];W=int(np.ceil((z1-z0)/step));H=40;z=z0+(np.arange(W)+.5)*(z1-z0)/W;front=np.interp(z,prof[:,0],prof[:,1]);g=np.interp(z,prof[:,0],prof[:,2]);h=np.interp(z,prof[:,0],prof[:,3]);u=(np.arange(H)+.5)/H
# first half of rows front from bottom to top; second half top from front to back
U=u[:,None];X=np.where(U<.5,front[None,:],front[None,:]-width*(U-.5)*2);Y=g[None,:]+h[None,:]*np.minimum(2*U,1);Z=np.broadcast_to(z,(H,W));P=np.stack((X,Y,Z),axis=-1);N=np.zeros_like(P);N[:H//2,:,0]=1.;N[H//2:,:,1]=1.
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -42<q['cameraLocalM'][2]<110]
# sparse reservoir per texel: top 5 camera samples ranked by geometric support
K=5;score=np.zeros((K,H,W),'f4');color=np.zeros((K,H,W,3),'u1');count=np.zeros((H,W),'u2')
for i,q in enumerate(poses):
 id=q['id'];C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld']);d=P-C;D0=np.linalg.norm(d,axis=-1);Q=d@R;u0=(np.arctan2(Q[...,0],-Q[...,2])%(2*np.pi))/(2*np.pi);v0=.5-np.arcsin(np.clip(Q[...,1]/np.maximum(D0,1e-8),-1,1))/np.pi
 cosine=np.sum(-d*N,axis=-1)/np.maximum(D0,1e-8)
 lab=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));v=np.clip((v0*lab.shape[0]).astype(int),0,lab.shape[0]-1);u=np.clip((u0*lab.shape[1]).astype(int),0,lab.shape[1]-1);mask=cv2.erode(np.isin(lab,[1,3,4]).astype('u1'),np.ones((3,3),'u1'))[v,u]>0
 a=np.load(Path('capture/depth')/(id+'.npz'));hh,ww=a['shape'];depth=np.zeros(hh*ww,'f4');depth[a['index']]=a['depth'];depth=depth.reshape(hh,ww);dist,ii=distance_transform_edt(depth<=0,return_indices=True);vv=np.clip((v0*hh).astype(int),0,hh-1);uu=np.clip((u0*ww).astype(int),0,ww-1);dep=depth[ii[0,vv,uu],ii[1,vv,uu]];res=np.abs(dep-D0);valid=mask&(D0<25)&(cosine>.18)&(dist[vv,uu]<2.7)&(res<.48)&(dep>0)
 if not valid.any():continue
 im=np.array(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));rgb=cv2.remap(im,(u0*im.shape[1]-.5).astype('f4'),(v0*im.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 # reject clearly non-masonry (saturated clothes, bright highlights, green leaves)
 a0=rgb.astype('f4')/255;lum=a0@np.array([.2126,.7152,.0722]);valid&=(a0.max(-1)-a0.min(-1)<.14)&(lum>.055)&(lum<.70)
 sc=np.where(valid,cosine**1.2*np.exp(-res/.27)/np.sqrt(D0),0);count+=valid
 # insert into sorted five highest candidates
 for k in range(K):
  keep=sc>score[k];oldS=score[k].copy();oldC=color[k].copy();score[k][keep]=sc[keep];color[k][keep]=rgb[keep];sc=np.where(keep,oldS,sc);rgb=np.where(keep[...,None],oldC,rgb)
 print(i,id,'support',int((count>=2).sum()),flush=True)
A=color.astype('f4');A[score<=0]=np.nan
import warnings
with warnings.catch_warnings():
 warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(A,axis=0);delta=np.nanmedian(np.abs(A-med[None]),axis=(0,3))
good=(count>=2)&(delta<28)&np.isfinite(med).all(-1);rgb=np.nan_to_num(med).astype('u1');alpha=np.where(good,255,0).astype('u1');rgba=np.dstack((rgb,alpha))[::-1];Image.fromarray(rgba).save(out/'seat-native-atlas-749.png')
np.savez_compressed(out/'seat-native-support-749-private.npz',count=count,good=good)
rep={'texelPitchAlongM':float((z1-z0)/W),'atlasSize':[W,H],'surfacePixels':int(W*H),'supportedPixels':int(good.sum()),'observedMedianRGB':np.median(med[good],axis=0).tolist() if good.any() else None,'frontSupportedPixels':int(good[:H//2].sum()),'topSupportedPixels':int(good[H//2:].sum()),'limits':'Actual same-scene training native color on estimated solid seat profile, two-camera minimum, robust chroma/depth/semantic gates. Alpha=zero for all unsupported holes. Dusk radiance not intrinsic albedo.'};(out/'seat-bake-749-public.json').write_text(json.dumps(rep,indent=2));print(rep)
