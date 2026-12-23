"""Seamless sky-only photographic appearance using 2015 CC BY-SA 4.0
sky crops. This is a synthesized cloud environment, not a reconstruction
of the chronological sky or a measured lighting map. The calibrated sparse
sky reprojection experiment had visible patch edges and was rejected.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,cv2
p=argparse.ArgumentParser();p.add_argument('originals',type=Path);p.add_argument('base',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
W,H=2048,1024
base=cv2.resize(cv2.imread(str(a.base)),(W,H),interpolation=cv2.INTER_CUBIC).astype('float32')
# Broad sky-only crops of original 1100×825 views, no architecture or people.
# Overlap the longitude sectors generously and feather in elevation.
patches=[(1,(0,0,1100,245),.03),(7,(0,0,605,295),.29),(13,(0,0,750,225),.55),(0,(0,0,1100,180),.78)]
theta=(np.arange(W)+.5)/W;alt=(.5-(np.arange(H)+.5)/H)*180
rgb=np.zeros_like(base);den=np.zeros((H,W),'float32')
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
for i,(x0,y0,x1,y1),center in patches:
 src=cv2.imread(str(a.originals/f'{i:03}.jpg'));h,w=src.shape[:2]
 crop=src[int(y0*h/825):int(y1*h/825),int(x0*w/1100):int(x1*w/1100)]
 # Limit exposure changes and retain multiscale actual cloud variation.
 f=crop.astype('float32');median=np.median(f.reshape(-1,3),0);f=np.clip((f-median)*1.10+np.array([188,188,186]),0,255)
 offset=(theta-center+.5)%1-.5;span=.19
 u=np.clip((offset/(2*span)+.5)*(crop.shape[1]-1),0,crop.shape[1]-1)
 v=np.clip((1-(alt-1)/42)*(crop.shape[0]-1),0,crop.shape[0]-1)
 U,V=np.meshgrid(u,v);sample=cv2.remap(f,U.astype('float32'),V.astype('float32'),cv2.INTER_CUBIC)
 weight=(smooth(1-np.abs(offset)/span)[None,:]*smooth((alt-1)/13)[:,None]*smooth((49-alt)/14)[:,None]).astype('float32')
 rgb+=sample*weight[...,None];den+=weight
cloud=rgb/np.maximum(den[...,None],1e-6)
blend=(np.minimum(den,1)*.91)[...,None]
out=np.uint8(np.clip(base*(1-blend)+cloud*blend,0,255))
cv2.imwrite(str(a.output),out,[cv2.IMWRITE_WEBP_QUALITY,90])
print(json.dumps({'sourceIndices':[p[0] for p in patches],'derived_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'license':'CC BY-SA 4.0; Soramimi 2015 + Poly Haven CC0','changes':'Cropped sky-only source imagery, exposure normalization, circumferential overlap and elevation feathering. Synthetic cloud continuation; not measured atmospheric geometry or matching weather observation.'},indent=2))
