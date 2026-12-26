"""Deterministic original physical materials, no photograph pasted. Scale informed by near native rectifications.
Do not claim calibrated albedo or exact block joints."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,zoom
from PIL import Image
O=Path(__file__).resolve().parent;rng=np.random.default_rng(44736);N=1536;repeat=4.8
x=(np.arange(N)+.5)/N*repeat;y=(np.arange(N)+.5)/N*repeat;X,Y=np.meshgrid(x,y)
def field(n,sig=1):
 data=rng.normal(0,1,(n,n));data=gaussian_filter(data,sig,mode='wrap');data=(data-data.mean())/max(data.std(),1e-8);a=zoom(data,N/n,order=1,mode='wrap')[:N,:N]
 if a.shape!=(N,N):a=np.pad(a,((0,N-a.shape[0]),(0,N-a.shape[1])),mode='wrap')
 return a
broad=field(48,1.1);medium=field(192,.9);fine=field(512,.35);micro=rng.normal(0,1,(N,N))
def make(name,dx,dy,grout,base,baseJ,rough):
 nx=round(repeat/dx);ny=round(repeat/dy);ix=np.floor(X/dx).astype(int);iy=np.floor(Y/dy).astype(int)
 # regular paving; occasional staggered rows observed in native source. Small controlled edge variation.
 phase=(iy%2)*.5*dx
 u=(X+phase)%dx;ix=np.floor((X+phase)/dx).astype(int)%nx;v=Y%dy
 # 0.5–1mm edge irregularity from authored stone noise, no arbitrary large jagged shapes.
 border=np.minimum(np.minimum(u,dx-u),np.minimum(v,dy-v))+.00085*medium
 dist=border-grout/2;interior=np.clip(dist/.004,0,1);interior=interior*interior*(3-2*interior)
 stone=np.array(base)+rng.normal(0,baseJ,(ny,nx,1))[iy%ny,ix]+(.035*broad+.022*medium+.012*fine+.006*micro)[...,None]
 # slight warmer/cooler grain
 stone+=np.stack([.006*medium,.004*broad,-.004*medium],-1)
 grout_rgb=np.array(base)*.56+(.01*broad+.008*fine)[...,None]
 rgb=stone*interior[...,None]+grout_rgb*(1-interior[...,None]);rgb=np.clip(rgb,0,1)
 # authored grayscale relative height, shader bump distance 4–6mm. Peaks inside, broad stone variation.
 height=np.clip(.12+.72*interior+.025*broad+.05*medium+.04*fine+.013*micro,0,1)
 rmap=np.clip(rough+.035*broad+.035*fine+.035*(1-interior),.65,1)
 Image.fromarray(np.uint8(rgb*255)).save(O/(name+'-basecolor.png'))
 Image.fromarray(np.uint8(height*255)).save(O/(name+'-height.png'))
 Image.fromarray(np.uint8(rmap*255)).save(O/(name+'-roughness.png'))
make('plaza-setts',.16,.16,.006,[.47,.485,.475],.025,.84)
make('plaza-slabs',.32,.60,.008,[.68,.67,.655],.026,.82)
