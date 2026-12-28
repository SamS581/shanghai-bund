"""Reconstruct the prominent continuous northern canopy from multi-view
source segmentation, using a conservative silhouette visual hull.
Vegetation silhouette is not true photogrammetric surface geometry; use
source-supported volume and actual ground tests, not arbitrary tree rows.
No foreground people/vehicle reconstruction."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_closing,binary_opening,binary_dilation,label,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};train=[i for i,q in cs.items()if q['part']=='training'];reserve=[i for i,q in cs.items()if q['part']=='reserve']
masks={}
for i,q in cs.items():
 a=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float)/255;rr,g,b=a.transpose(2,0,1);m=(g>rr*.82)&(g>b+.018)&(g<.38)&(g>.035);m[:140]=False;m[320:]=False;m[:,400:]=False
 m=binary_closing(m,iterations=3);m=binary_opening(m,iterations=2);lab,n=label(m);counts=np.bincount(lab.ravel());counts[0]=0;m=lab==np.argmax(counts);m=binary_dilation(m,iterations=3);masks[i]=m
def projection(i,X):
 q=cs[i];v=(X-C[i])@np.array(q['cameraFrame']).T;uv=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]+off[i];return uv,v[:,2]
# Source silhouette rays set the spatial search bounds. Sample canopy pixels
# across plausible world heights 2–19m, filter forward depths 45–650m.
bounds=[]
for i in train:
 y,x=np.where(masks[i]);uv=np.c_[x[::60],y[::60]];q=cs[i];v=np.c_[(uv-off[i]-np.array(q['principal']))/q['focalPx'],np.ones(len(uv))]@np.array(q['cameraFrame']);v/=np.linalg.norm(v,axis=1)[:,None]
 for h in (3.,7.,12.,16.,19.):
  ok=abs(v[:,1])>1.e-6;t=np.full(len(v),-1.);t[ok]=(h-C[i,1])/v[ok,1];good=(t>45)&(t<650);pts=C[i]+v[good]*t[good,None];bounds.extend(np.c_[pts[:,0],-pts[:,2]].tolist())
bounds=np.array(bounds);lo=np.maximum(np.quantile(bounds,.04,axis=0),[-1000,-600]);hi=np.minimum(np.quantile(bounds,.96,axis=0),[700,1000]);print('ray-derived bounds',lo,hi,flush=True)
xs=np.arange(np.floor(lo[0]/2)*2,np.ceil(hi[0]/2)*2+1,2.);ys=np.arange(np.floor(lo[1]/2)*2,np.ceil(hi[1]/2)*2+1,2.);zs=np.arange(3.,20.,2.);X,Y,Z=np.meshgrid(xs,ys,zs,indexing='ij');P=np.c_[X.ravel(),Z.ravel(),-Y.ravel()];support=np.zeros(len(P),np.uint8);seen=np.zeros(len(P),np.uint8);holds=np.zeros(len(P),np.uint8);hseen=np.zeros(len(P),np.uint8)
for i in train+reserve:
 uv,d=projection(i,P);u=np.rint(uv[:,0]).astype(int);v=np.rint(uv[:,1]).astype(int);good=(d>45)&(d<650)&(u>=0)&(u<1500)&(v>=0)&(v<600);idx=np.flatnonzero(good);hit=masks[i][v[idx],u[idx]];ss,nn=(support,seen) if i in train else (holds,hseen);ss[idx]+=hit;nn[idx]+=1
# Require apparent green canopy in at least 3 training views, no contrary
# visible train view, and majority of visible reserve masks. Remain explicit
# that reserve mask support is validation not source geometry training.
ok=(support>=3)&(support==seen);vol=ok.reshape(X.shape);L,n=label(vol);counts=np.bincount(L.ravel());counts[0]=0;order=np.argsort(counts)[::-1];out=[]
for k in order[:12]:
 if counts[k]<5:continue
 ids=np.flatnonzero(L.ravel()==k);pts=np.c_[P[ids,0],-P[ids,2],P[ids,1]];hs=holds[ids];hv=hseen[ids];ratio=np.divide(hs,hv,where=hv>0,out=np.zeros(len(hs),float));out.append(dict(component=int(k),voxels=int(len(ids)),bbox=[pts.min(0).tolist(),pts.max(0).tolist()],medianReservedMaskRatio=float(np.median(ratio)),reservedVisible=int((hv>0).sum())))
 idx=np.flatnonzero(L.ravel()==k)
 print('component',out[-1],flush=True)
np.savez_compressed(R/'northern-canopy-visual-hull-private.npz',xs=xs,ys=ys,zs=zs,trainSupport=support.reshape(X.shape),trainSeen=seen.reshape(X.shape),reserveSupport=holds.reshape(X.shape),reserveSeen=hseen.reshape(X.shape),components=L)
(R/'northern-canopy-visual-hull-audit-private.json').write_text(json.dumps(dict(voxelM=2.,totalVoxels=len(P),trainingSupported=int(ok.sum()),components=out,limits='Source silhouette visual hull not measured solid surface; actual land and existing occlusion audit required.'),indent=2));print('train voxel total',ok.sum())
