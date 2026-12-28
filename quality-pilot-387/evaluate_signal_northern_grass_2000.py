"""Compare actual candidate vs prior in independently withheld, source-defined
green lawn area. Moving people/cart and non-green vegetation excluded. The
source color mask is fixed before comparing either render."""
from pathlib import Path
import numpy as np,cv2,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];P=np.load(R/'northern-grass-strip-private.npz')['points'];pub={}
for i in (52,53):
 name='northern-canopy-reserve-west52-private.jpg' if i==52 else 'nearby-night-neighbor-dusk-original-compass-ultrawide-0-private.jpg'
 im=cv2.imread(str(R/name))[...,::-1];im=cv2.resize(im,(1300,976),interpolation=cv2.INTER_AREA);im=im[400:878,:559];src=im.astype(np.float32)/255;r,g,b=src.transpose(2,0,1);l=src@np.array([.2126,.7152,.0722])
 d=(P-C[i])@A.T;uv=np.rint(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]).astype(int);x,y=uv.T;y-=400;ok=(d[:,2]>0)&(x>=0)&(x<559)&(y>=0)&(y<478);support=np.zeros((478,559),np.uint8);support[y[ok],x[ok]]=1;support=cv2.dilate(support,np.ones((9,9),np.uint8))>0
 mask=(g>1.15*r)&(g>1.38*b)&(g-b>.10)&(l>.18)&(l<.70)&support;mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
 metrics={}
 for k in ('prior','candidate'):
  f=R/f'northern-grass-reserve{i}-{k}-private.png';a=cv2.imread(str(f))[...,::-1];a=cv2.resize(a,(559,478)).astype(np.float32)/255
  metrics[k]={'lawnMeanRGBError':float(np.abs(a[mask]-src[mask]).mean()),'lawnMedianRGB':np.median(a[mask],axis=0).tolist(),'wholeCropMeanRGBError':float(np.abs(a-src).mean())}
 pub[str(i)]={'eligibleLawnPixels':int(mask.sum()),'sourceMedianRGB':np.median(src[mask],axis=0).tolist(),**metrics}
 print(i,pub[str(i)])
 cv2.imwrite(str(R/f'northern-grass-reserve{i}-fixed-mask-private.png'),mask.astype('uint8')*255)
(R/'northern-grass-reserve-public.json').write_text(json.dumps({'limits':'Two whole reserve source images; source green color and projected observed lawn footprint predefine evaluation mask. No individual blade correspondence; static grass appearance only.', 'views':pub},indent=2))
