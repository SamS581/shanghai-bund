"""Fit physical map sign top corners from explicit training-only marks,
then rectify visible public wayfinding sign pixels into its plane. Exclude
people and the occluded bottom; inferred solid thickness and lower material.
Private source crops/atlas must not be publicly redistributed."""
import numpy as np,cv2,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-lawn-landward-support-private.npz');h=float(G['height']);marks=json.loads((R/'northern-lawn-sign-marks-private.json').read_text())
def uv(row,p):
 m=marks[str(row)];return np.array(p)/m['scale']+np.array(m['crop'][:2])
def fit(key):
 M=np.zeros((3,3));rhs=np.zeros(3);obs=[]
 for i,m in marks.items():
  i=int(i);p=uv(i,m[key]);d=np.r_[(p-K[:2,2])/K[0,0],1]@A;d/=np.linalg.norm(d);B=np.eye(3)-np.outer(d,d);M+=B;rhs+=B@C[i];obs.append((i,p))
 p=np.linalg.solve(M,rhs);err=[]
 for i,q in obs:
  d=(p-C[i])@A.T;z=d[:2]/d[2]*K[0,0]+K[:2,2];err.append(float(np.linalg.norm(z-q)))
 return p,err
l,el=fit('tl');r,er=fit('tr');top=(l+r)/2;right=r-l;right[1]=0;width=np.linalg.norm(right);right/=width;assert .45<width<1.2 and 1.3<top[1]-h<2.4
# Plane is vertical, top corners leveled to their mean.
height=float(top[1]-h);W,H=240,540;u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);P=top+(u[...,None]-.5)*width*right;P[:,:,1]-=v*height
colors=[];valids=[]
for i,m in marks.items():
 i=int(i);im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1];mask=np.zeros(im.shape[:2],np.uint8);poly=uv(i,m['visiblePolygon']);cv2.fillPoly(mask,[np.rint(poly).astype(int)],1)
 d=(P-C[i])@A.T;xy=d[...,:2]/d[...,2,None]*K[0,0]+K[:2,2];x,y=xy.transpose(2,0,1);a=cv2.remap(im,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);ok=cv2.remap(mask,x.astype(np.float32),y.astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;colors.append(a.astype(np.float32));valids.append(ok)
colors=np.array(colors);valid=np.array(valids);count=valid.sum(0);a=np.full((H,W,3),[67,77,80],np.float32);cons=count>=2
import warnings
with warnings.catch_warnings():
 warnings.simplefilter('ignore',RuntimeWarning);arr=np.nanmedian(np.where(valid[:,:,:,None],colors,np.nan),axis=0)
a[cons]=arr[cons];# soften bounded transition into inferred lower metal
from scipy.ndimage import gaussian_filter
alpha=gaussian_filter(cons.astype(np.float32),1.1);a=np.where(cons[...,None],a,np.array([67,77,80],np.float32));a=(a*alpha[...,None]+np.array([67,77,80],np.float32)*(1-alpha[...,None])).clip(0,255).astype(np.uint8)
cv2.imwrite(str(R/'northern-lawn-sign-front-atlas-private.png'),a[...,::-1]);np.savez_compressed(R/'northern-lawn-sign-plane-private.npz',top=top,right=right,width=width,height=height,visibleMask=cons)
pub={'limits':'Three distinct training views, approximate native-crop top corner marks; lower sign obscured by anonymous visitors and inferred from adjacent turf level. Two-view median pixels only; unobserved lower metal inferred.','topWidthM':float(width),'heightAboveExistingLawnM':height,'cornerResidualsPx':[el,er],'nativeObservedAtlasPixels':int(cons.sum()),'atlasSize':[W,H],'twoViewCoverageFraction':float(cons.mean())}
(R/'northern-lawn-sign-fit-public.json').write_text(json.dumps(pub,indent=2));print(pub)
