"""Preselected two-object enhancement evaluated on new complete reserve cameras.
Tower ROIs derive only from frozen physical shape/model coordinates. Source-only
skyline and whole-frame errors reported; all four views retained.
"""
import cv2,numpy as np,json
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
gold=json.load(open(O/'east-gold-cylinder-fit-public.json'));X,Z=gold['worldCenterXZ'];r=gold['radiusMeters'];lo,hi=gold['estimatedVisibleFacadeHeightRange'];t=np.linspace(0,2*np.pi,256);G=np.concatenate([np.c_[X+r*np.cos(t),np.full(len(t),h),Z+r*np.sin(t)]for h in [lo,hi]])
P=np.load(O/'east-selected-green-high53-private.npz')['position'];out=[]
for i in [52,64,70,82]:
 p=O/f'east{i}-two-landmarks-selected-private.png';base=O/f'east{i}-current-private.png'
 if not (p.exists() and base.exists()):continue
 a=cv2.imread(str(base));b=cv2.imread(str(p))
 if a is None or b is None:continue
 ref=cv2.resize(cv2.imread(str(O/f'view{i:02d}-private.jpg')),(900,525),interpolation=cv2.INTER_AREA)[:423].astype(float);ea=abs(a.astype(float)-ref).mean(2);eb=abs(b.astype(float)-ref).mean(2)
 im,_=load(i);m=skyline_mask(im);m[int(cy-4):]=False;m=cv2.resize(m.astype('uint8'),(900,525),interpolation=cv2.INTER_NEAREST)[:423].astype(bool)
 q={'row':i,'cropBefore':float(ea.mean()),'cropAfter':float(eb.mean()),'skylineBefore':float(ea[m].mean()),'skylineAfter':float(eb[m].mean()),'changedPixelFraction':float(np.any(a!=b,axis=2).mean()),'objects':{}}
 for name,W in [('gold-cylinder',G),('green-high',P)]:
  v=(W-C[i])@A.T;xy=(v[:,:2]/v[:,2,None]*F+[cx,cy])*.75;mn=np.maximum(np.floor(xy.min(0)-4).astype(int),0);mx=np.minimum(np.ceil(xy.max(0)+4).astype(int),[900,423]);x0,y0=mn;x1,y1=mx
  q['objects'][name]={'fixedRectangle':[int(x0),int(y0),int(x1),int(y1)],'before':float(ea[y0:y1,x0:x1].mean()),'after':float(eb[y0:y1,x0:x1].mean())}
 out.append(q);print(q)
(O/'east-two-landmarks-novel-evaluation-public.json').write_text(json.dumps({'limits':'Four additional whole-photo reserves excluded from new fitting and prior selections. Candidate geometry and material subset frozen before reading these photos. Actual same-camera Cycles. Earlier baseline historical project may have used these photos.','rows':out},indent=2))
