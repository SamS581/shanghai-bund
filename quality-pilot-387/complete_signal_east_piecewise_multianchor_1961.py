"""Piecewise planar completion for a distant skyline, using only new training stereo.
Depth planes inferred inside source-colour segments; no held-out pixels or
camera-dependent billboard. Observed anchors remain identifiable in output.
"""
import cv2,numpy as np,json,sys
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import slic
from pathlib import Path
from dense_signal_east_planesweep_1958 import J,O,C,F,W,H,cx,cy,A,load
cv2.setNumThreads(4);rng=np.random.default_rng(1959)
ref=int(sys.argv[1]);im,_=load(ref);lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float)
D=np.load(O/f'east-native-surface{ref}-private.npz');P=D['position'];uv=D['uv'];yy,xx=np.mgrid[:H,:W]
px=np.rint(uv[:,0]*W-.5).astype(int);py=np.rint((1-uv[:,1])*H-.5).astype(int)
z=(P-C[ref])@A[2];depth=np.zeros((H,W),np.float32);depth[py,px]=z
observed=np.zeros((H,W),bool);observed[py,px]=D['observed'];cross=np.zeros((H,W),bool);cross[py,px]=D['supported']
src=np.load(O/f'dense-ref{ref}-private.npz');mask=np.zeros((H,W),bool);mask[:src['skyline'].shape[0]]=src['skyline']
if ref==59:mask[505:,409:478]=False
if ref==77:mask[540:,532:575]=False
# no water plane texture: keep only skyline up to geometric horizon + 4 pixels
mask[int(cy+4):]=False
# 550 photo-colour segments in skyline region, no sky or lamp included.
labels=slic(cv2.cvtColor(im,cv2.COLOR_BGR2RGB).astype(float)/255,n_segments=550,compactness=9,sigma=.8,start_label=1,mask=mask,enforce_connectivity=True,channel_axis=-1)
out=np.where(mask,depth,0);plane=np.zeros((H,W),bool);segrows=[]
for k in np.unique(labels):
 if not k:continue
 m=labels==k;measured=m&observed;Y,X=np.nonzero(measured);Z=depth[Y,X]
 if len(Z)<8:continue
 xc=float(X.mean());yc=float(Y.mean());B=np.c_[(X-xc)/100.,(Y-yc)/100.,np.ones(len(X))];T=800/Z
 # fit the dominant inverse-depth plane robustly, permitting constant-depth facade if support is tiny.
 best=None
 weights=np.where(cross[Y,X],1.5,1.0)
 tests=[]
 tests.append(np.array([0.,0.,np.median(T)]))
 if len(T)>=12 and X.std()>3 and Y.std()>3:
  for _ in range(28):
   q=rng.choice(len(T),3,replace=False)
   try:a=np.linalg.solve(B[q],T[q])
   except np.linalg.LinAlgError:continue
   if np.linalg.norm(a[:2])>.8:continue
   tests.append(a)
 for a in tests:
  e=np.abs(B@a-T)/T;ok=e<.045;score=weights[ok].sum()
  if best is None or score>best[0]:best=(score,a,ok)
 if best is None:continue
 score,a,ok=best; frac=ok.mean()
 if frac<.62 or ok.sum()<8:continue
 # regularize slope on low-support or near-collinear regions
 if ok.sum()>=12 and X[ok].std()>3 and Y[ok].std()>3:
  bw=B[ok]*np.sqrt(weights[ok,None]);tw=T[ok]*np.sqrt(weights[ok]);reg=np.diag([.15,.15,0.])
  a=np.linalg.solve(bw.T@bw+reg,bw.T@tw)
 e=np.abs(B@a-T)/T
 if np.median(e)>.05:continue
 yp,xp=np.nonzero(m);pred=800/np.maximum(.1,(xp-xc)/100*a[0]+(yp-yc)/100*a[1]+a[2])
 lo,hi=np.percentile(Z[ok],[5,95]);pred=np.clip(pred,max(320,lo*.90),min(2000,hi*1.10))
 # do not replace a measured point whose depth implies another surface
 old=depth[yp,xp];anchor=observed[yp,xp];good=(~anchor)|(np.abs(old-pred)<np.maximum(22,pred*.05))
 good&=(C[ref,1]+(cy-yp-.5)*pred/F>-2.5)
 out[yp[good],xp[good]]=pred[good];plane[yp[good],xp[good]]=True
 segrows.append({'segment':int(k),'sampleCount':int(len(Z)),'inliers':int(ok.sum()),'area':int(m.sum()),'absoluteMedianRelativeInverseDepthError':float(np.median(e))})
# Second bounded local completion uses only physically plausible adjacent inferred segments;
# distinguish this inference from plane-filled regions, no large blank filled indiscriminately.
dist,nearest=distance_transform_edt(out==0,return_indices=True);new=out[nearest[0],nearest[1]]
cd=np.linalg.norm(lab-lab[nearest[0],nearest[1]],axis=2)
fill=(out==0)&mask&(dist<=28)&(new>0)&(cd<34)&(C[ref,1]+(cy-yy-.5)*new/F>-2.5)
out[fill]=new[fill]
ys,xs=np.nonzero(out>0);z=out[ys,xs];vid=np.full(out.shape,-1,np.int32);vid[ys,xs]=np.arange(len(z),dtype=np.int32)
P=np.c_[(xs+.5-cx)*z/F,(ys+.5-cy)*z/F,z]@A+C[ref];UV=np.c_[(xs+.5)/W,1-(ys+.5)/H]
a=vid[:-1,:-1];b=vid[:-1,1:];c=vid[1:,:-1];d=vid[1:,1:]
tri=np.concatenate([np.stack([a,c,b],axis=2).reshape(-1,3),np.stack([b,c,d],axis=2).reshape(-1,3)]);tri=tri[np.all(tri>=0,axis=1)]
zz=z[tri];tri=tri[(zz.max(1)-zz.min(1))<np.maximum(24,zz.min(1)*.047)]
np.savez_compressed(O/f'east-native-piecewise{ref}-private.npz',position=P.astype('float32'),uv=UV.astype('float32'),triangles=tri.astype('int32'),observed=observed[ys,xs],supported=cross[ys,xs],plane=plane[ys,xs],localCompletion=fill[ys,xs])
color=cv2.applyColorMap(np.uint8(np.clip((out-320)/1680,0,1)*255),cv2.COLORMAP_TURBO);color[out<=0]=0;cv2.imwrite(str(O/f'east-native-piecewise{ref}-depth-private.png'),color)
rep={'planeSegments':len(segrows),'segmentedSkylinePixels':int(mask.sum()),'measuredAnchorPixels':int(observed[ys,xs].sum()),'multiMapAnchorPixels':int(cross[ys,xs].sum()),'planeFilledPixels':int((plane&~observed).sum()),'localColourBoundedCompletionPixels':int(fill.sum()),'surfaceVertices':len(P),'surfaceTriangles':len(tri),'segmentFits':segrows,'limits':'Inferred piecewise inverse-depth planes estimated within source-colour segments, anchored by measured long-baseline stereo; includes bounded colour-gated gap fill. No held-out camera pixels used. Neither completeness nor realism claimed until actual independent render.'}
(O/f'east-native-piecewise{ref}-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='segmentFits'})
