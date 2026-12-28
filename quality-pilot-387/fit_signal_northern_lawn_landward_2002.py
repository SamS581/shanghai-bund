"""Reconstruct larger lawn footprint using direct landward and longitudinal
views of the SAME six calibrated training panoramas. Count distinct cameras
not duplicate directions; first fit at existing physical lawn height and
compare small height offsets without reserves."""
import numpy as np,json,cv2
from pathlib import Path
from scipy.ndimage import label
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-fixed-height-support-private.npz');A0=np.load(R/'northern-canopy-training-cameras-private.npz');A1=np.load(R/'northern-lawn-landward-calibration-private.npz');C=A1['C'];rows=A1['training'];M0=np.load(R/'northern-lawn-training-masks-private.npz')['masks'];M1=np.load(R/'northern-lawn-landward-masks-private.npz')['masks'];F,N,base=Q['F'],Q['N'],Q['base'];sp=.14;tt=np.arange(-48,35,sp);nn=np.arange(5.5,15,sp);T,U=np.meshgrid(tt,nn,indexing='ij');XZ=base+T[...,None]*F+U[...,None]*N;xz=XZ.reshape(-1,2);height=float(Q['height'])
def proj(P,i,A,K,M,kind):
 d=(P-C[i])@A.T;uv=np.rint(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]).astype(int);x,y=uv.T;h,w=M.shape;ok=(d[:,2]>1)&(x>=0)&(x<w)&(y>=0)&(y<h);u=np.clip(x,0,w-1);v=np.clip(y,0,h-1);zone=(u<w*.53)&(v>h*.48)if kind==0 else(v>h*.42)&(v<h*.70)
 return ok&(M[v,u]>0),ok&zone
def fit(h):
 P=np.c_[xz[:,0],np.full(len(xz),h),xz[:,1]];sup=np.zeros(len(P),np.int16);land=np.zeros(len(P),np.int16);vis=np.zeros(len(P),np.int16)
 for i,m0,m1 in zip(rows,M0,M1):
  a,b=proj(P,i,A0['A'],A0['K'],m0,0);c,d=proj(P,i,A1['A'],A1['K'],m1,1);sup+=a|c;land+=c;vis+=b|d
 mask=((sup>=3)&(land>=2)&(sup>=vis*.55)).reshape(T.shape);la,num=label(mask);ss=np.bincount(la.ravel());ss[0]=0;mask=np.isin(la,np.flatnonzero(ss>=30));return P,mask,sup,land
trials=[]
for off in (-.35,-.20,0,.20,.35):
 p,m,s,l=fit(height+off);trials.append({'heightOffsetM':off,'supportedAreaM2':float(m.sum()*sp*sp),'fourPlusCameraCells':int(np.sum(m.ravel()&(s>=4))),'fivePlusCameraCells':int(np.sum(m.ravel()&(s>=5)))})
 print(trials[-1])
# Keep actual existing lawn elevation, not maximizing broad photo overlap.
p,occ,sup,land=fit(height);ii,jj=np.where(occ);np.savez_compressed(R/'northern-lawn-landward-support-private.npz',points=p[occ.ravel()],occupancy=occ,gridXZ=XZ,spacing=sp,tt=tt,nn=nn,F=F,N=N,base=base,height=height,cameraSupport=sup.reshape(T.shape),landwardSupport=land.reshape(T.shape))
pub={'limits':'Same six training cameras, direct landward+longitudinal views; 3+ distinct cameras, at least 2 landward, majority visible agreement, existing lawn plane not survey. No scene modification or reserve selection.','areaM2':float(occ.sum()*sp*sp),'cells':int(occ.sum()),'fourPlusCameraCells':int(np.sum(occ.ravel()&(sup>=4))),'fivePlusCameraCells':int(np.sum(occ.ravel()&(sup>=5))),'heightOffsetTrials':trials}
(R/'northern-lawn-landward-support-public.json').write_text(json.dumps(pub,indent=2));print(pub)
