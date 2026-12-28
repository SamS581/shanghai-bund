"""Compare matched views on the same fixed projected upper path and neutral
source pavement ROI. Local reserve only, not a globally held-out photo.
The crop's gradient measures detail but is not proof of photorealism."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];P=np.load(R/'upper-paving-triangle-projection-private.npz')
V=P['vertices'];T=P['triangles'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);world=V@B
i=57;w,h=750,562
src=cv2.resize(cv2.imread(str(R/f'northern-upper-deck-local-eval{i}-private.jpg'))[...,::-1],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
d=(world-C[i])@A.T;uv=(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2])*np.array([w/1500,h/1125]);mask=np.zeros((h,w),np.uint8)
# Positive-depth triangles; clip excessively distant screen coordinates.
for ids in T:
 if not (d[ids,2]>.1).all():continue
 pts=np.clip(np.rint(uv[ids]),-5000,5000).astype(np.int32)
 if pts[:,0].max()<0 or pts[:,0].min()>=w or pts[:,1].max()<0 or pts[:,1].min()>=h:continue
 cv2.fillConvexPoly(mask,pts,1)
l=src@np.array([.2126,.7152,.0722]);yy,xx=np.indices((h,w));gray=(src.max(2)-src.min(2)<.16)&(l>.20)&(l<.83)&(yy>h*.44)
mask=cv2.erode(mask,np.ones((3,3),np.uint8))>0
mask=cv2.morphologyEx((mask&gray).astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
cv2.imwrite(str(R/'upper-paving-native-tiles-eval-mask-private.png'),mask.astype('uint8')*255)
gradmask=cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8))>0
def grads(a):
 x=cv2.Sobel(a.astype('float32'),-1,1,0,ksize=3);y=cv2.Sobel(a.astype('float32'),-1,0,1,ksize=3);return np.sqrt(x*x+y*y)
sg=grads(l);res={'limits':'Approximate projected pre-existing upper path and neutral source color mask, lower image. Some occluders may remain. Row57 locally reserved for the deck extension, not globally held out. Gradient RMS or error not equivalent to perceptual realism.','fixedPixels':int(mask.sum()),'gradientPixels':int(gradmask.sum()),'sourceMeanGradient':float(sg[gradmask].mean())}
for variant in ('extension','cap1024','native-tiles'):
 f=R/f'northern-upper-deck-local-eval{i}-{variant}-render-private.png'
 if not f.exists():continue
 a=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;assert a.shape==src.shape;al=a@np.array([.2126,.7152,.0722]);ag=grads(al)
 res[variant]={'fixedPhotoRGBError':float(abs(a[mask]-src[mask]).mean()),'wholeFrameRGBError':float(abs(a-src).mean()),'meanGradient':float(ag[gradmask].mean()),'gradientMAE':float(abs(ag[gradmask]-sg[gradmask]).mean())}
print(json.dumps(res,indent=2));(R/'upper-paving-native-tiles-eval-public.json').write_text(json.dumps(res,indent=2))
