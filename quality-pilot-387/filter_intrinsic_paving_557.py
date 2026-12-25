"""Suppress broad stripe-edge halos while keeping persistent small-scale stone detail."""
from PIL import Image
import numpy as np,cv2,json
from pathlib import Path
cv2.setNumThreads(1);p=Path('quality-pilot-387')
for name in ['tile-07','tile-11']:
 d=p/f'intrinsic-paving-556-{name}';A=np.asarray(Image.open(d/'intrinsic-detail.png').convert('RGBA'));valid=(A[:,:,3]>127).astype('f4');gain=A[:,:,0].astype('f4')/127.5;log=np.log(np.maximum(gain,.1));den=cv2.GaussianBlur(valid,(0,0),5.0);sm=cv2.GaussianBlur(log*valid,(0,0),5.0)/np.maximum(den,1e-5)
 # Detail includes actual tile joints and localized texture; keep some
 # medium scale detail, suppress halo and clamp light overshoot.
 dlog=.9*(log-sm)+.16*log;gain=np.exp(np.clip(dlog,-.40,.12));dist=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3);alpha=np.clip(dist/12.,0,1)*np.clip((den-.55)/.35,0,1);R=A.copy();R[:,:,:3]=np.uint8(np.repeat((gain*.5*255+.5)[:,:,None],3,axis=2));R[:,:,3]=np.uint8(alpha*255+.5);Image.fromarray(R).save(d/'intrinsic-detail-filtered.png',compress_level=3);print(name,'alpha area mean',float(alpha.mean()),'min/max gain',float(gain.min()),float(gain.max()))
