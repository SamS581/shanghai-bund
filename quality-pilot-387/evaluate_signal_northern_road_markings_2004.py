"""Evaluate actual road paint candidate in separate local reserve photo.
Source masks only exclude obvious chroma/occlusion; tiny distant region
and moving traffic limit independent pixel comparisons."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');G=np.load(R/'northern-road-paint-grid-private.npz');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');num,lab,st,cent=cv2.connectedComponentsWithStats(G['paint'].astype(np.uint8),8);keep=np.isin(lab,[i for i in range(1,num) if st[i,cv2.CC_STAT_AREA]>=18]);P=np.c_[G['X'][keep],G['Y'][keep],G['Z'][keep]];i=53;w,h=750,562
src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
d=(P-Q['C'][i])@Q['A'].T;uv=(d[:,:2]/np.maximum(d[:,2,None],1e-5)*Q['K'][0,0]+Q['K'][:2,2])*np.array([w/1500,h/1125]);xy=np.rint(uv).astype(int);mask=np.zeros((h,w),np.uint8);inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)&(d[:,2]>0);mask[xy[inside,1],xy[inside,0]]=1;mask=cv2.dilate(mask,np.ones((3,3),np.uint8))>0
l=src@np.array([.2126,.7152,.0722]);mask&=(src.max(2)-src.min(2)<.18)&(l>.16)&(l<.86)
cv2.imwrite(str(R/'northern-road-reserve53-fixed-mask-private.png'),mask.astype(np.uint8)*255);rep={'limits':'Local reserve53 not used for road fit; sparse distant projected region, source traffic may occlude. Not globally withheld, no claim complete real crossing.','regionPixels':int(mask.sum()),'sourceMedianLuma':float(np.median(l[mask]))}
for v in ('sign-prior','road-markings'):
 f=R/f'northern-lawn-landward-reserve{i}-{v}-render-private.png'
 if not f.exists():continue
 a=cv2.imread(str(f));assert a is not None;a=a[...,::-1].astype(np.float32)/255;al=a@np.array([.2126,.7152,.0722]);rep[v]={'regionRGBError':float(abs(a[mask]-src[mask]).mean()),'medianLuma':float(np.median(al[mask])),'wholeFrameRGBError':float(abs(a-src).mean())}
print(json.dumps(rep,indent=2));(R/'northern-road-reserve53-evaluation-public.json').write_text(json.dumps(rep,indent=2))
