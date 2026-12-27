"""Assemble a fixed 3D surface using independent long-baseline depth maps.
Only training reference 59 supplies its native fixed colour texture; other
training maps corroborate and fill observed depth. Small bounded infill is
tracked separately and never described as measured. Reserved views are unused.
"""
import cv2,json,numpy as np,sys
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from dense_signal_east_planesweep_1958 import J,O,C,F,W,H,cx,cy,A,load
cv2.setNumThreads(6)
ref=int(sys.argv[1]);refs=[53,59,68,77];im,_=load(ref);lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
def world(i,d):
 y,x=np.nonzero(d>0);z=d[y,x];v=np.c_[(x+.5-cx)*z/F,(y+.5-cy)*z/F,z]
 return x,y,z,v@A+C[i]
def depth_in_ref(i,d):
 x,y,z,X=world(i,d);v=(X-C[ref])@A.T;zz=v[:,2];pix=v[:,:2]/zz[:,None]*F+[cx-.5,cy-.5];px,py=np.rint(pix).astype(int).T
 valid=(px>=0)&(px<W)&(py>=0)&(py<H)&(X[:,1]>-2.5)&(zz>310)&(zz<2100)
 x,y,px,py,zz=x[valid],y[valid],px[valid],py[valid],zz[valid]
 other,_=load(i)
 # Photometric occlusion rejection (rather than moving the source colour into the wrong building).
 col=np.abs(other[y,x].astype(np.float32)-im[py,px].astype(np.float32)).mean(axis=1)
 good=col<29;px,py,zz=px[good],py[good],zz[good]
 # per-map nearest depth splat limited to one raster pixel radius
 zmap=np.full(H*W,np.inf,np.float32)
 for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
  a,b=px+dx,py+dy;k=(a>=0)&(a<W)&(b>=0)&(b<H)
  np.minimum.at(zmap,b[k]*W+a[k],zz[k])
 zmap=zmap.reshape(H,W);zmap[~np.isfinite(zmap)]=0
 return zmap
data={i:np.load(O/f'dense-ref{i}-private.npz') for i in refs};depth=data[ref]['depth'];sky=np.zeros((H,W),bool);sky[:data[ref]['skyline'].shape[0]]=data[ref]['skyline']
if ref==59:sky[505:,409:478]=False
if ref==77:sky[540:,532:575]=False # training source near lamp
local=depth.copy();x,y,z,X=world(ref,local);local[y[X[:,1]<-2.5],x[X[:,1]<-2.5]]=0
maps=np.stack([local if i==ref else depth_in_ref(i,data[i]['depth']) for i in refs])
# Select majority-compatible depth hypotheses; when groups disagree, prefer the local measured one
# over a case of projected foreground or disocclusion. No source reserves.
scores=[]
for i in range(len(refs)):
 z=maps[i];ok=(maps>0)&(z[None]>0)&(np.abs(maps-z[None])<np.maximum(21,z[None]*.035))
 scores.append(ok.sum(axis=0))
scores=np.stack(scores);idx=np.argmax(scores+np.array([0,.15,0,0])[:,None,None],axis=0);best=np.take_along_axis(maps,idx[None],axis=0)[0];count=np.take_along_axis(scores,idx[None],axis=0)[0]
near=(maps>0)&(best[None]>0)&(np.abs(maps-best[None])<np.maximum(21,best[None]*.035));mean=(maps*near).sum(axis=0)/np.maximum(near.sum(axis=0),1)
observed=np.where(count>=2,mean,local);observed[~sky]=0
cross=(count>=2)&(observed>0)
# restrict to ground or skyline volume, not river reflections.
x,y,z,X=world(ref,observed);bad=X[:,1]<-2.5;observed[y[bad],x[bad]]=0;cross[y[bad],x[bad]]=False
# fill small holes with a bounded, colour-gated nearest *observed* depth.
dist,ix=distance_transform_edt(observed==0,return_indices=True)
n=observed[ix[0],ix[1]];delta=np.linalg.norm(lab-lab[ix[0],ix[1]],axis=2)
# lower city band must not spill into the river or the yellow nearby lamp.
yy,xx=np.mgrid[:H,:W]; inferred=(observed==0)&sky&(dist<=15)&(delta<27)&(n>0)
worldY=C[ref,1]+(cy-yy-.5)*n/F
inferred&=(worldY>-2.5)
# reject extremely bright, warm close fixture colour below most tower silhouette
inferred&=~((yy>cy-55)&(im[:,:,2]>220)&(im[:,:,1]>180)&(im[:,:,0]<105))
Z=np.where(inferred,n,observed)
# Keep triangle topology tight (avoid long stretched surfaces between buildings).
# Grid at native 1200 sample resolution. Each triangle is fixed 3D geometry.
vid=np.full(Z.shape,-1,np.int32);ys,xs=np.nonzero(Z>0);z=Z[ys,xs];vid[ys,xs]=np.arange(len(z),dtype=np.int32)
P=np.c_[(xs+.5-cx)*z/F,(ys+.5-cy)*z/F,z]@A+C[ref]
UV=np.c_[(xs+.5)/W,1-(ys+.5)/H]
a=vid[:-1,:-1];b=vid[:-1,1:];c=vid[1:,:-1];d=vid[1:,1:]
tri=np.concatenate([np.stack([a,c,b],axis=2).reshape(-1,3),np.stack([b,c,d],axis=2).reshape(-1,3)])
tri=tri[np.all(tri>=0,axis=1)];tz=z[tri];ok=tz.max(1)-tz.min(1)<np.maximum(25,tz.min(1)*.055);tri=tri[ok]
print('points',len(P),'tris',len(tri),'cross',cross.sum(),'observed',(observed>0).sum(),'infill',inferred.sum(),flush=True)
np.savez_compressed(O/f'east-native-surface{ref}-private.npz',position=P.astype('float32'),uv=UV.astype('float32'),triangles=tri.astype('int32'),observed=(observed[ys,xs]>0),supported=cross[ys,xs])
cv2.imwrite(str(O/f'east-native-surface{ref}-depth-private.png'),np.where(Z[...,None]>0,cv2.applyColorMap(np.uint8(np.clip((Z-320)/1680,0,1)*255),cv2.COLORMAP_TURBO),0))
rep={'primaryTrainingRow':ref,'references':refs,'rawMapSamples':{str(i):int((data[i]['depth']>0).sum()) for i in refs},'observedPixels':int((observed>0).sum()),'independentDepthMapAgreement':int(cross.sum()),'boundedInferredPixels':int(inferred.sum()),'vertices':len(P),'triangles':len(tri),'completionMaxPixels':15,'limits':'Surface geometry assembled in fixed world frame from registered training depths, texture is native original training row 59 only. Bounded depth completion is separately tagged. The reconstruction has visible holes and is not validated until independent renders.'}
(O/f'east-native-surface{ref}-public.json').write_text(json.dumps(rep,indent=2))
