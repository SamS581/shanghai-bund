"""Actual independent comparison of common upper landmark planes.
Per-object test rectangle is projected solely from fixed training geometry
while photo-derived silhouette mask is source-only. All rows reported.
"""
import cv2,numpy as np,json
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,skyline_mask,load
D=np.load(O/'east-common-landmark53-private.npz');rep=json.load(open(O/'east-common-landmark-planes-public.json'));groups=[];off=0
for q in rep['landmarks']:
 if not q['selectedForTrial']:continue
 n=q['vertices'];groups.append((q['landmark'],D['position'][off:off+n]));off+=n
assert off==len(D['position'])
rows=[]
for i in [45,60,73,85,52,64,70,82]:
 p=O/f'east{i}-common-landmarks-private.png';before=O/f'east{i}-current-private.png'
 if not (p.exists() and before.exists()):continue
 a=cv2.imread(str(before)).astype(float);b=cv2.imread(str(p)).astype(float);h,w=a.shape[:2];im,_=load(i);m=skyline_mask(im);m[int(cy-4):]=False;m=cv2.resize(m.astype('uint8'),(900,525),interpolation=cv2.INTER_NEAREST)[:423].astype(bool)
 ref=cv2.resize(cv2.imread(str(O/f'view{i:02d}-private.jpg')),(900,525),interpolation=cv2.INTER_AREA)[:423].astype(float);err1=abs(a-ref).mean(2);err2=abs(b-ref).mean(2)
 q={'row':i,'wholeCropBefore':float(err1.mean()),'wholeCropAfter':float(err2.mean()),'wholeSkylineBefore':float(err1[m].mean()),'wholeSkylineAfter':float(err2[m].mean()),'landmarks':[]}
 for name,P in groups:
  v=(P-C[i])@A.T;xy=(v[:,:2]/v[:,2,None]*F+[cx,cy])*.75;lo=np.maximum(np.floor(xy.min(0)-4).astype(int),0);hi=np.minimum(np.ceil(xy.max(0)+4).astype(int),[w,h]);x0,y0=lo;x1,y1=hi
  e1=err1[y0:y1,x0:x1];e2=err2[y0:y1,x0:x1]
  q['landmarks'].append({'landmark':name,'fixedRectangle':[int(x0),int(y0),int(x1),int(y1)],'before':float(e1.mean()),'after':float(e2.mean()),'changedPixelFraction':float(np.any(a[y0:y1,x0:x1]!=b[y0:y1,x0:x1],axis=2).mean())})
 rows.append(q)
(O/'east-common-landmark-evaluation-public.json').write_text(json.dumps({'limits':'Per-object rectangles derived from fitted training geometry only. Actual offline same-camera renders. Source mask no candidate selection; individual rectangles may overlap other buildings.','rows':rows},indent=2))
for q in rows:print(q['row'],'sky',round(q['wholeSkylineBefore'],2),round(q['wholeSkylineAfter'],2),'landmarks',[(v['landmark'],round(v['before'],2),round(v['after'],2)) for v in q['landmarks']])
