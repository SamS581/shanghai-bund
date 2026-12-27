"""Actual independently reserved cylinder tests. Fixed ROI from training-fit
cylinder projection, no hand-tuned photo regions. Compare all static crop and
physical tower ROI, separate from previous flat landmark trial.
"""
import cv2,numpy as np,json
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
q=json.load(open(O/'east-gold-cylinder-fit-public.json'));X,Z=q['worldCenterXZ'];r=q['radiusMeters'];lo,hi=q['estimatedVisibleFacadeHeightRange'];t=np.linspace(0,2*np.pi,256);P=np.concatenate([np.c_[X+r*np.cos(t),np.full(len(t),h),Z+r*np.sin(t)]for h in [lo,hi]])
report=[]
for i in [45,60,73,85,52,64,70,82]:
 p=O/f'east{i}-gold-cylinder-private.png';base=O/f'east{i}-current-private.png'
 if not(p.exists() and base.exists()):continue
 before=cv2.imread(str(base));after=cv2.imread(str(p))
 if before is None or after is None:continue
 v=(P-C[i])@A.T;xy=(v[:,:2]/v[:,2,None]*F+[cx,cy])*.75;mn=np.maximum(np.floor(xy.min(0)-4).astype(int),0);mx=np.minimum(np.ceil(xy.max(0)+4).astype(int),[900,423]);x0,y0=mn;x1,y1=mx
 ref=cv2.resize(cv2.imread(str(O/f'view{i:02d}-private.jpg')),(900,525),interpolation=cv2.INTER_AREA)[:423].astype(float);a=np.abs(before.astype(float)-ref).mean(2);b=np.abs(after.astype(float)-ref).mean(2)
 im,_=load(i);mask=skyline_mask(im);mask[int(cy-4):]=False;mask=cv2.resize(mask.astype('uint8'),(900,525),interpolation=cv2.INTER_NEAREST)[:423].astype(bool)
 row={'row':i,'fixedTowerROI':[int(x0),int(y0),int(x1),int(y1)],'towerBefore':float(a[y0:y1,x0:x1].mean()),'towerAfter':float(b[y0:y1,x0:x1].mean()),'wholeSkylineBefore':float(a[mask].mean()),'wholeSkylineAfter':float(b[mask].mean()),'cropBefore':float(a.mean()),'cropAfter':float(b.mean())}
 report.append(row);print(row)
(O/'east-gold-cylinder-evaluation-public.json').write_text(json.dumps({'limits':'Actual offline render, fixed geometric tower-region rectangle from training fit. Source-only skyline mask and full crop; no reserve source used in fitting.','rows':report},indent=2))
