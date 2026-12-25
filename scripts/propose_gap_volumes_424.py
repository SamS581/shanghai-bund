"""Locate truly missing building masses using independent stereo points and
multiple actual residual silhouette observations. No floating point patches.
Cluster ground-plane evidence and estimate bounded solid volumes; unseen
sides and bases are inferred, explicitly not a city survey."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');out=p/'gap-volumes-424';out.mkdir(exist_ok=True);sources=[]
for s in json.load(open(p/'physical-sources-413-east/manifest.json'))['sources']:
 if s['mode']!='dusk':continue
 q=np.load(p/'physical-sources-413-east'/(s['key']+'-visibility.npz'));I=q['objectId'];h,w=I.shape
 mask=cv2.dilate(np.uint8(I>0),np.ones((11,11),'u1'))>0;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((w,h),Image.Resampling.BOX))[...,3]>150;sources.append((s,mask,A))
def vote(P):
 inside=np.zeros(len(P),'u1');support=np.zeros(len(P),'u1');neg=np.zeros(len(P),'u1');visible=np.zeros(len(P),'u1')
 for s,I,A in sources:
  cam=(P-np.asarray(s['cameraWorldM']))@np.asarray(s['rotationWorldToCamera']).T;K=np.asarray(s['intrinsicsNormalized']);uv=(cam[:,:2]/np.maximum(cam[:,2,None],1e-6)*K[:2]+K[2:])*[I.shape[1],I.shape[0]];xy=np.floor(uv).astype('i4');ok=(cam[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<I.shape[1])&(xy[:,1]>=0)&(xy[:,1]<I.shape[0]);j=np.where(ok)[0];x=xy[j,0];y=xy[j,1];visible[j]+=1;inside[j]+=I[y,x];support[j]+=A[y,x]&~I[y,x];neg[j]+=~A[y,x]&~I[y,x]
 return inside,support,neg,visible
D=p/'dense-city-410';meta=json.load(open(D/'metrics.json'));X=[];cam=[]
for k,q in enumerate(meta['referenceViews']):
 a=np.load(D/(q['id']+'-east.npz'));ok=a['valid']&(a['agree']>=2);x=a['world'][ok];X.append(x);cam.append(np.full(len(x),k,'i2'))
P=np.concatenate(X);cam=np.concatenate(cam);inside,sup,neg,vis=vote(P);good=(inside==0)&(sup>=3)&(P[:,1]>12)&(P[:,0]>260)
Q=P[good];C=cam[good];print('multi-source residual points',len(Q),flush=True)
# 8m XZ grid connected components, only dense cells supported by >=2 cameras.
step=8.;origin=np.array([200.,-1800.]);shape=(450,350);xy=np.floor((Q[:,[0,2]]-origin)/step).astype('i4');ok=(xy[:,0]>=0)&(xy[:,0]<shape[1])&(xy[:,1]>=0)&(xy[:,1]<shape[0]);Q=Q[ok];C=C[ok];xy=xy[ok];idx=xy[:,0]+shape[1]*xy[:,1];cnt=np.bincount(idx,minlength=np.prod(shape));pairs=np.unique(np.column_stack([idx,C]),axis=0);support=np.bincount(pairs[:,0],minlength=np.prod(shape));mask=((cnt>=5)&(support>=2)).reshape(shape).astype('u1');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),'u1'));n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8);lab=labels[xy[:,1],xy[:,0]]
rows=[]
for k in range(1,n):
 b=Q[lab==k];c=C[lab==k]
 if len(b)<45 or len(np.unique(c))<4:continue
 # Reserve independent maps before fitting bounds.
 tr=c%5!=2;te=~tr
 if tr.sum()<30 or te.sum()<8:continue
 A=b[tr];B=b[te];lo=np.percentile(A,[5,5,5],axis=0)[0];hi=np.percentile(A,[95,95,95],axis=0)[0];center=np.median(A,axis=0);print('cluster',k,len(A),len(B),'center',center.tolist(),'bounds',lo.tolist(),hi.tolist(),flush=True)
 # Determine the horizontal direction from the measured front patch; choose
 # a conservative rectangular footprint around its horizontal extent.
 XZ=A[:,[0,2]];mid=np.median(XZ,axis=0);cov=np.cov(XZ.T);val,U=np.linalg.eigh(cov);t=U[:,-1];normal=U[:,0];
 if normal[0]<0:normal=-normal
 along=(XZ-mid)@t;perp=(XZ-mid)@normal;alo,ahi=np.percentile(along,[3,97]);plo,phi=np.percentile(perp,[5,95]);bottom=-3.4;top=min(np.percentile(A[:,1],94),np.percentile(B[:,1],95))+3
 if ahi-alo<10 or ahi-alo>130 or top<20 or phi-plo>90:continue
 # Depth bounds are inferred from actual front measurements and intentionally
 # limited, extrapolate interior no more than 16m behind measured front.
 front=np.percentile(perp,20);back=max(front+12,min(phi+8,front+40));rows.append({'id':k,'fitPoints':len(A),'reservedPoints':len(B),'centerXZ':mid.tolist(),'tangentXZ':t.tolist(),'normalXZ':normal.tolist(),'alongRangeM':[float(alo),float(ahi)],'normalRangeM':[float(front),float(back)],'heightM':float(top),'observedHeightRangeM':np.percentile(A[:,1],[5,95]).tolist(),'limits':'Bounded inferred volume around multi-source actual measured front patch, not exact footprint or unseen side.'})
(out/'candidate-report.json').write_text(json.dumps({'residualPoints':len(Q),'candidates':rows,'limits':'Five calibrated frozen training source masks, no existing modeled silhouette overlap at measured samples. Geometry fitting reserves every fifth depth map, no whole-image holdout used.'},indent=2));np.savez_compressed(out/'residual-points.npz',world=Q,reference=C);print('candidates',len(rows),flush=True)
