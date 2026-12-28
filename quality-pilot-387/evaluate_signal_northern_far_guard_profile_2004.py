"""Fixed projection of measured top/base guard endpoints into extra local
evaluation panorama; compare whole region without claiming exact source
alignment or measured bar profile. Local fit holdout, not global holdout."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Q=np.load(R/'northern-lawn-landward-calibration-private.npz');D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text())
C,A,K=Q['C'],Q['A'],Q['K'];P=np.array([D[k]['point'] for k in ('topLeft','topRight','baseRight','baseLeft')])
i=57;w,h=750,562
src=cv2.resize(cv2.imread(str(R/f'northern-upper-deck-local-eval{i}-private.jpg'))[...,::-1],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
d=(P-C[i])@A.T;assert(d[:,2]>0).all();uv=(d[:,:2]/d[:,2:]*K[0,0]+K[:2,2])*np.array([w/1500,h/1125])
mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,np.rint(uv).astype(np.int32),1);mask=cv2.dilate(mask,np.ones((9,9),np.uint8))>0
cv2.imwrite(str(R/'north-far-guard-evaluation-mask-private.png'),mask.astype('uint8')*255)
sl=src@np.array([.2126,.7152,.0722]);src_dark=sl<.18
res={'limits':'Fixed measured guard span projected into local reserve photo (not used to fit rail); holdout not necessarily globally withheld; area includes real background and possible moving people. Guard profile inferred.','regionPixels':int(mask.sum()),'sourceDarkFraction':float(src_dark[mask].mean())}
for v in ('native-tiles','far-guard','guard-profile'):
 im=R/f'northern-upper-deck-local-eval{i}-{v}-render-private.png'
 if not im.exists():continue
 a=cv2.imread(str(im));assert a is not None;a=a[...,::-1].astype(np.float32)/255;l=a@np.array([.2126,.7152,.0722]);dark=l<.18
 res[v]={'fixedRegionRGBError':float(abs(a[mask]-src[mask]).mean()),'darkFraction':float(dark[mask].mean()),'darkMaskIoU':float((dark&src_dark&mask).sum()/max(1,(mask&(dark|src_dark)).sum())),'wholeFrameRGBError':float(abs(a-src).mean())}
print(json.dumps(res,indent=2));(R/'north-far-guard-evaluation-public.json').write_text(json.dumps(res,indent=2))
