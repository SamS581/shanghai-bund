"""Recover missing lower portions of the actual mature roadside crowns from
six independent landward training masks and existing root/canopy geometry.
Only voxels close to current mature foliage or inferred rooted trunks; no
unsupported floating crown or inferred identity. Separate reserves untouched."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.spatial import cKDTree
from scipy.ndimage import label,binary_opening,binary_closing
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=np.load(R/'northern-landward-vegetation-class-mask-private.npz');rows,masks=D['rows'],D['masks'];G=np.load(R/'mature-landward-canopy-actual-world-samples-private.npz');B=json.loads((R/'mature-landward-canopy-actual-world-bounds-private.json').read_text());old=np.vstack([G['object0'],G['object2']]);T=np.array([np.mean([x['boundsMin'],x['boundsMax']],axis=0)for x in B['trunks']if x['name'].startswith('1675')]);assert len(T)>=5
# Inferred grounded trunk neighborhood; bounded by actual existing mature
# canopy source geometry, with lower volume tested rather than raising crowns.
sp=.35;lo=np.min(T[:,[0,2]],axis=0)-6;hi=np.max(T[:,[0,2]],axis=0)+6;xs=np.arange(lo[0],hi[0]+sp,sp);ys=np.arange(.0,13.0+sp,sp);zs=np.arange(lo[1],hi[1]+sp,sp);shape=(len(xs),len(ys),len(zs));P=np.stack(np.meshgrid(xs,ys,zs,indexing='ij'),-1).reshape(-1,3);near,ix=cKDTree(old).query(P,k=1);rootDist,_=cKDTree(T[:,[0,2]]).query(P[:,[0,2]],k=1);veg=np.zeros(len(P),np.uint8);neutral=np.zeros(len(P),np.uint8);visible=np.zeros(len(P),np.uint8)
for i,mask in zip(rows,masks):
 d=(P-C[i])@A.T;uv=(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]);x,y=np.rint(uv).astype(int).T;h,w=mask.shape;ok=(d[:,2]>1)&(x>=0)&(x<w)&(y>=0)&(y<h)&(y>=.07*h)&(y<.49*h);idx=np.flatnonzero(ok);v=mask[y[ok],x[ok]];veg[idx]+=v==1;neutral[idx]+=v==2;visible[idx]+=1
strict=(veg>=4)&(neutral<=1)&(visible>=4)&(near>=.48)&(near<=2.8)&(rootDist<=7.);occ=strict.reshape(shape);# remove tiny isolated components; never expand beyond source-supported mask
lab,k=label(occ);cnt=np.bincount(lab.ravel());cnt[0]=0;keep=np.flatnonzero(cnt>=12);occ=np.isin(lab,keep)&strict.reshape(shape);sel=P[occ.ravel()];
# Quantize and keep native source color estimates as a physically guided
# palette; dark directional source color is not calibrated leaf reflectance.
colors=[];valid=[]
for i,mask in zip(rows,masks):
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255.;d=(sel-C[i])@A.T;uv=(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]);x,y=np.rint(uv).astype(int).T;h,w=mask.shape;ok=(d[:,2]>1)&(x>=0)&(x<w)&(y>=0)&(y<h);xx=np.clip(x,0,w-1);yy=np.clip(y,0,h-1);c=im[yy,xx];colors.append(c);valid.append(ok&(mask[yy,xx]==1))
if len(sel):
 import warnings
 with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);col=np.nanmedian(np.where(np.asarray(valid)[...,None],np.asarray(colors),np.nan),axis=0)
else:col=np.empty((0,3))
np.savez_compressed(R/'mature-landward-lower-canopy-trial-private.npz',points=sel,colors=col,spacing=sp,vegVotes=veg[occ.ravel()],neutralVotes=neutral[occ.ravel()],existingDistance=near[occ.ravel()],rootDistance=rootDist[occ.ravel()]);rep={'trainingViews':len(rows),'testedVoxels':len(P),'selectedVoxels':len(sel),'supportVolumeM3':float(len(sel)*sp**3),'components':len(keep),'medianNewDistanceFromExistingFoliageM':float(np.median(near[occ.ravel()]))if len(sel)else None,'medianSourceColor':np.median(col,axis=0).tolist()if len(sel)else None,'limits':'Multi-view silhouettes and existing inferred trunk support only; unknown exact leaf depth, branches, occlusion and material reflectance. No source reserve used.'};print(rep,flush=True);(R/'mature-landward-lower-canopy-trial-public.json').write_text(json.dumps(rep,indent=2))
