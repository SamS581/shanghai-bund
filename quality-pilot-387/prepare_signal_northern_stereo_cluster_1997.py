"""Select the only sparse canopy cluster with multiple independent camera
pairs, bound its inferred volume to measured points, and recover compatible
source color statistics. No inferred plant placed automatically."""
from pathlib import Path
import numpy as np,json,cv2
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'northern-canopy-stereo-private.npz');P=D['points'];H=D['supportedHull'];rec=D['records'];Q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];n,lab=connected_components(cdist(P,P)<2.5);candidates=[]
for j in range(n):
 ind=np.flatnonzero(lab==j);pairs=np.unique(rec[ind,:2],axis=0);unique=np.unique(np.round(P[ind]/.3).astype(int),axis=0)
 if len(unique)>=5 and len(pairs)>=2 and len(np.unique(pairs))>=4:candidates.append(ind)
assert len(candidates)==1
I=candidates[0];pts=P[I];dist,_=cKDTree(pts).query(H);h=H[dist<=1.3];assert len(h)>0
# Remove low confidence color observations and use consensus for appearance
# statistics, not direct baked photometric leaf color.
colors=[];support=[]
for i in map(int,Q['rows']):
 im=cv2.imread(str(R/f'northern-canopy-training{i}-private.jpg'))[...,::-1].astype('float32')/255;a=(h-C[i])@A.T;uv=np.rint(a[:,:2]/np.maximum(a[:,2,None],1e-6)*K[0,0]+K[:2,2]).astype(int);x,y=uv.T
 rgb=im[np.clip(y,0,im.shape[0]-1),np.clip(x,0,im.shape[1]-1)];r,g,b=rgb.T;lum=rgb@np.array([.2126,.7152,.0722]);ok=(a[:,2]>0)&(x>=0)&(x<im.shape[1])&(y>=0)&(y<im.shape[0])&(g>r*.86)&(g>b*1.075)&(lum>.015)&(lum<.43)
 rgb[~ok]=np.nan;colors.append(rgb);support.append(ok)
c=np.stack(colors);sup=np.sum(support,axis=0);valid=sup>=3;h=h[valid];col=np.nanmedian(c[:,valid],axis=0);sup=sup[valid]
root=np.median(pts[:,[0,2]],axis=0)
# Relative terrain and collision audit follows before creating any model.
np.savez_compressed(R/'northern-stereo-main-cluster-private.npz',points=pts,voxels=h,colors=col,support=sup,sourceIndices=I,rootXZ=root)
rep={'limits':'Single cluster of multi-pair stereo observations; inferred local silhouette support within1.3m of points; source RGB includes dusk lighting and is not albedo.','sparsePoints':len(pts),'uniquePointCells':len(np.unique(np.round(pts/.3).astype(int),axis=0)),'trainingCameras':len(np.unique(rec[I,:2])),'independentPairs':len(np.unique(rec[I,:2],axis=0)),'corroboratedLocalVoxels':len(h),'extentM':np.ptp(h,axis=0).tolist(),'medianEncodedAppearanceRGB':np.median(col,axis=0).tolist()}
(R/'northern-stereo-main-cluster-public.json').write_text(json.dumps(rep,indent=2));print(rep)
