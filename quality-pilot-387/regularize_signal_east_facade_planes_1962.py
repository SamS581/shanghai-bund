"""Join stereo-backed superpixels into coherent vertical facade planes.
The purpose is to reduce transverse depth jitter and disocclusion cracks,
rather than adding increasingly many disconnected photo cells. Source-only
photograph segmentation and measured depths; no reserve pixels used.
"""
import sys,json,cv2,numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import slic
from dense_signal_east_planesweep_1958 import O,C,F,W,H,cx,cy,A,load
cv2.setNumThreads(5);rng=np.random.default_rng(1962);ref=int(sys.argv[1])
D=np.load(O/f'east-native-surface{ref}-private.npz');P=D['position'];uv=D['uv'];x=np.rint(uv[:,0]*W-.5).astype(int);y=np.rint((1-uv[:,1])*H-.5).astype(int)
z=(P-C[ref])@A[2];Z=np.zeros((H,W),np.float32);Z[y,x]=z;obs=np.zeros((H,W),bool);obs[y,x]=D['observed'];sup=np.zeros((H,W),bool);sup[y,x]=D['supported']
im,_=load(ref);mask=np.zeros((H,W),bool);raw=np.load(O/f'dense-ref{ref}-private.npz')['skyline'];mask[:raw.shape[0]]=raw;mask[int(cy+4):]=False
if ref==59:mask[505:,409:478]=False
if ref==77:mask[540:,532:575]=False
lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float);labels=slic(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)/255.,n_segments=480,compactness=11,sigma=.7,start_label=1,mask=mask)
yy,xx=np.mgrid[:H,:W];maxl=labels.max();mode=np.zeros(maxl+1);count=np.zeros(maxl+1,int);colors=np.zeros((maxl+1,3))
for k in range(1,maxl+1):
 m=labels==k;o=m&obs;q=Z[o];count[k]=len(q);colors[k]=lab[m].mean(0)
 if len(q)>=5:mode[k]=np.median(q)
# Build region adjacency by shared contour; merge stereo-compatible surfaces.
edges=set()
for l,r in [(labels[:,:-1],labels[:,1:]),(labels[:-1],labels[1:])]:
 q=np.stack([l.ravel(),r.ravel()],1);q=q[(q[:,0]>0)&(q[:,1]>0)&(q[:,0]!=q[:,1])]
 edges.update(tuple(v) for v in np.unique(np.sort(q,axis=1),axis=0))
parent=np.arange(maxl+1)
def root(k):
 while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
 return k
# Depth agreement stronger than color; avoid merging near/far buildings. Region mode remains
# bounded by all constituents so a series of small jumps cannot chain across the city.
lo=mode.copy();hi=mode.copy()
scores=[]
for a,b in edges:
 if mode[a] and mode[b]:
  dz=abs(mode[a]-mode[b])/min(mode[a],mode[b]);dc=np.linalg.norm(colors[a]-colors[b]);scores.append((dz+.0007*dc,a,b))
for _,a,b in sorted(scores):
 i,j=root(a),root(b)
 if i==j:continue
 depmin=min(lo[i],lo[j]);depmax=max(hi[i],hi[j]);diff=depmax-depmin
 if diff>max(32,depmin*.05) or np.linalg.norm(colors[a]-colors[b])>47:continue
 parent[j]=i;lo[i]=depmin;hi[i]=depmax
roots=np.array([root(k) for k in range(maxl+1)]);merged=roots[labels];output=np.zeros((H,W),np.float32);planes=np.zeros((H,W),bool);reports=[]
# robust vertical plane inverse depth is linear in horizontal projection coordinate.
for k in np.unique(merged):
 if not k:continue
 region=merged==k;measured=region&obs;Y,X=np.nonzero(measured);d=Z[Y,X]
 if len(d)<7:continue
 x0=X.mean();B=np.c_[(X-x0)/100,np.ones(len(X))];T=800/d
 # test constant and stable slanted planes
 fits=[np.array([0,np.median(T)])]
 for _ in range(36):
  idx=rng.choice(len(T),2,replace=False)
  if abs(B[idx[0],0]-B[idx[1],0])<.035:continue
  a=np.linalg.solve(B[idx],T[idx])
  if abs(a[0])>.55:continue
  fits.append(a)
 weight=np.where(sup[Y,X],1.5,1.0);best=None
 for a in fits:
  err=np.abs(B@a-T)/T;good=err<.045;score=weight[good].sum()
  if best is None or score>best[0]:best=(score,a,good)
 _,a,good=best
 if good.mean()<.59 or good.sum()<7:continue
 if X[good].std()>5 and good.sum()>=13:
  b=B[good]*np.sqrt(weight[good,None]);t=T[good]*np.sqrt(weight[good]);a=np.linalg.solve(b.T@b+np.diag([.3,0]),b.T@t)
 mY,mX=np.nonzero(region);pred=800/np.maximum(.15,a[0]*(mX-x0)/100+a[1]);p5,p95=np.percentile(d[good],[5,95]);pred=np.clip(pred,max(320,p5*.90),min(2050,p95*1.10))
 # Regularize the entire compatible surface; intentionally avoid per-pixel depth jitter.
 valid=(C[ref,1]+(cy-mY-.5)*pred/F>-2.5)
 output[mY[valid],mX[valid]]=pred[valid];planes[mY[valid],mX[valid]]=True
 reports.append({'segmentCount':len(np.unique(labels[region])),'observedAnchors':int(len(d)),'inlierFraction':float(good.mean()),'area':int(valid.sum()),'medianRelativeError':float(np.median(np.abs(B@a-T)/T))})
# Fill unmodeled small photo segments using nearest *stable plane*, not noisy per-pixel stereo.
dist,ix=distance_transform_edt(output==0,return_indices=True);near=output[ix[0],ix[1]]
delta=np.linalg.norm(lab-lab[ix[0],ix[1]],axis=2)
fill=(output==0)&mask&(dist<=30)&(near>0)&(delta<32)&(C[ref,1]+(cy-yy-.5)*near/F>-2.5)
output[fill]=near[fill]
# Keep directly observed data in stubborn curved or unmodeled regions, but not invented far depths.
remaining=(output==0)&mask&obs;output[remaining]=Z[remaining]
# geometry interpolation inside each retained cell follows a vertically constant plane.
v,u=np.nonzero(output>0);zz=output[v,u];T=np.where(output>0,1/np.maximum(output,1),0)
left=np.roll(T,1,1);right=np.roll(T,-1,1);gp=(left>0)&(abs(left-T)<T*.035);gq=(right>0)&(abs(right-T)<T*.035)
gx=np.where(gp&gq,(right-left)*.5,np.where(gq,right-T,np.where(gp,T-left,0)))[v,u]
corners=np.array([[-.62,-.62],[.62,-.62],[.62,.62],[-.62,.62]],np.float32)
X=u[:,None]+.5+corners[None,:,0];Y=v[:,None]+.5+corners[None,:,1];d=1/np.maximum(1/zz[:,None]+gx[:,None]*corners[None,:,0],1/2100.)
pts=np.stack([(X-cx)*d/F,(Y-cy)*d/F,d],axis=-1)@A+C[ref];tex=np.stack([X/W,1-Y/H],axis=-1)
np.savez_compressed(O/f'east-native-regularized-cells{ref}-private.npz',position=pts.reshape(-1,3).astype('float32'),uv=tex.reshape(-1,2).astype('float32'),quads=np.arange(len(zz)*4,dtype=np.int32).reshape(-1,4),observed=obs[v,u],supported=sup[v,u],plane=planes[v,u])
col=cv2.applyColorMap(np.uint8(np.clip((output-320)/1680,0,1)*255),cv2.COLORMAP_TURBO);col[output<=0]=0;cv2.imwrite(str(O/f'east-native-regularized-depth{ref}-private.png'),col)
rep={'anchor':ref,'cells':len(zz),'mergedPlaneRegions':len(reports),'regionSegmentsJoined':sum(r['segmentCount'] for r in reports), 'maxSegmentsInRegion':max(r['segmentCount'] for r in reports),'planePixels':int(planes.sum()),'localFill':int(fill.sum()),'unmodeledObserved':int(remaining.sum()),'limits':'Vertical facade planes jointly fitted across neighboring compatible source-colour segments. Depth smoothing is explicitly inferred, anchored to stereo. No reserved imagery used; independent render pending.'}
(O/f'east-native-regularized-cells{ref}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
