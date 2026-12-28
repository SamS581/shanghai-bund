"""Fixed local source-view evaluation of the bounded upper deck patch.
Row57 is an extra patch-evaluation panorama not used for this fit; it is not
claimed a globally withheld project source. Use source-supported projected
footprint and gray static pavement pixels only."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];P=np.load(R/'northern-landward-upper-deck-source-support-private.npz')['points'];i=57
src=cv2.resize(cv2.imread(str(R/f'northern-upper-deck-local-eval{i}-private.jpg'))[...,::-1],(750,562),interpolation=cv2.INTER_AREA).astype(np.float32)/255;h,w=src.shape[:2];l=src@np.array([.2126,.7152,.0722]);d=(P-C[i])@A.T;uv=(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2])*np.array([w/1500,h/1125]);x,y=np.rint(uv).astype(int).T;ok=(d[:,2]>0)&(x>=0)&(x<w)&(y>=0)&(y<h);m=np.zeros((h,w),np.uint8);m[y[ok],x[ok]]=1;m=cv2.dilate(m,np.ones((7,7),np.uint8))>0
gray=(src.max(2)-src.min(2)<.18)&(l>.19)&(l<.85);mask=cv2.morphologyEx((m&gray).astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
cv2.imwrite(str(R/'northern-upper-deck-local-eval57-fixed-mask-private.png'),mask.astype('uint8')*255);rep={'limits':'Additional source row57 not in CP998 fit (54/55/56); locally withheld for this patch, not a globally withheld source. Fixed approximate source deck footprint and neutral pavement mask.','eligiblePixels':int(mask.sum())}
for v in ('prior','extension'):
 f=R/f'northern-upper-deck-local-eval{i}-{v}-render-private.png'
 if not f.exists():continue
 a=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;assert a.shape==src.shape;rep[v]={'fixedPavementRGBError':float(np.abs(a[mask]-src[mask]).mean()),'medianRGB':np.median(a[mask],axis=0).tolist()}
if 'extension'in rep:rep['errorReductionPercent']=100*(1-rep['extension']['fixedPavementRGBError']/rep['prior']['fixedPavementRGBError'])
(R/'northern-upper-deck-local-eval-public.json').write_text(json.dumps(rep,indent=2));print(rep)
