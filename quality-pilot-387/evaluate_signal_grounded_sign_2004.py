"""Fixed visible rectified sign region in extra local source view, wholly
excluded from three-way sign fit. Lower support hidden by people is not scored."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Q=np.load(R/'northern-lawn-sign-plane-private.npz');G=np.load(R/'northern-lawn-landward-support-private.npz');A=np.load(R/'northern-lawn-landward-calibration-private.npz');C,M,K=A['C'],A['A'],A['K'];i=53;w,h=750,562
src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
top,right,width=Q['top'],Q['right'],Q['width'];P=np.array([top-right*width/2,top+right*width/2,top+right*width/2,top-right*width/2]);P[2:,1]=top[1]-(top[1]-float(G['height']))*.78
d=(P-C[i])@M.T;uv=(d[:,:2]/d[:,2:]*K[0,0]+K[:2,2])*np.array([w/1500,h/1125])
mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,np.rint(uv).astype(np.int32),1);mask=cv2.erode(mask,np.ones((3,3),np.uint8))>0
cv2.imwrite(str(R/'northern-sign53-fixed-mask-private.png'),mask.astype('uint8')*255)
rep={'limits':'Extra local holdout row53, left edge of frame. Fixed projected upper 78% of the source-height sign avoids visible pedestrian occlusion near bottom; inferred lower height not evaluated. Source texture acquired from separate training panoramas.','regionPixels':int(mask.sum())}
for v in ('sign-prior','sign-grounded'):
 f=R/f'northern-lawn-landward-reserve{i}-{v}-render-private.png'
 if not f.exists():continue
 a=cv2.imread(str(f));assert a is not None;a=a[...,::-1].astype(np.float32)/255
 rep[v]={'signRGBError':float(abs(a[mask]-src[mask]).mean()),'wholeFrameRGBError':float(abs(a-src).mean())}
print(json.dumps(rep,indent=2));(R/'northern-grounded-sign-evaluation-public.json').write_text(json.dumps(rep,indent=2))
