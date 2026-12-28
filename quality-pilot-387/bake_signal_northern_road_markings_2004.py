"""Reconstruct only corroborated elongated native road paint candidates.
Reject source-scene occlusions, high-chroma traffic, ambiguous color and
vehicle-sized bright regions; no all-road photograph or invented lines."""
import cv2,numpy as np,json,itertools
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');G=np.load(R/'northern-road-training-ground-private.npz');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C=Q['C'];rows=G['rows'];X,Y,Z=G['X'],G['Y'],G['Z'];shape=X.shape;sp=float(G['spacing']);uvs=G['uvs'];vis=G['visibility'];cols=[];oks=[]
for a,i in enumerate(rows):
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg')).astype(np.float32)/255
 U=uvs[a,...,0]*im.shape[1]/1500;V=uvs[a,...,1]*im.shape[0]/1125;U=np.nan_to_num(U,nan=-1).astype(np.float32);V=np.nan_to_num(V,nan=-1).astype(np.float32)
 c=cv2.remap(im,U,V,cv2.INTER_LINEAR);l=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);ok=vis[a]&(c.max(2)-c.min(2)<.15)&(l>.20)&(l<.84)
 cols.append(c);oks.append(ok)
colors=np.array(cols);valid=np.array(oks);bestN=np.zeros(shape,int);bestRGB=np.zeros((*shape,3),np.float32);bestD=np.ones(shape,np.float32)
for a,b in itertools.combinations(range(len(rows)),2):
 if np.linalg.norm(C[rows[a]]-C[rows[b]])<1.3:continue
 d=np.abs(colors[a]-colors[b]).mean(2);ok=valid[a]&valid[b]&(d<.065)
 mid=(colors[a]+colors[b])*.5;compat=valid&(np.abs(colors-mid[None]).mean(3)<.066);cnt=compat.sum(0);mean=(colors*compat[...,None]).sum(0)/np.maximum(cnt[...,None],1)
 sel=ok&((cnt>bestN)|((cnt==bestN)&(d<bestD)));bestN[sel]=cnt[sel];bestRGB[sel]=mean[sel];bestD[sel]=d[sel]
l=cv2.cvtColor(bestRGB,cv2.COLOR_BGR2GRAY);supported=bestN>=2
# Only candidate paint significantly brighter than corroborated nearby road.
n=cv2.GaussianBlur(supported.astype('float32'),(15,15),0);local=cv2.GaussianBlur(l*supported,(15,15),0)/np.maximum(n,1e-8)
bright=supported&(l>.43)&(l-local>.085)&(n>.15)
# Keep connected narrow line-like components; suppress vehicle-size blobs.
num,lab,stats,cents=cv2.connectedComponentsWithStats(bright.astype(np.uint8),8);out=np.zeros(shape,bool);components=[]
for k in range(1,num):
 pts=np.argwhere(lab==k);area=len(pts)*sp**2
 if len(pts)<4 or area>4:continue
 P=pts[:,::-1]*sp;center=P.mean(0);_,S,Vh=np.linalg.svd(P-center,full_matrices=False);e=(P-center)@Vh.T;length,width=np.ptp(e,axis=0)+sp
 if length<.45 or width>.72 or length/max(width,1e-5)<2.2:continue
 out[lab==k]=True;components.append({'areaM2':float(area),'lengthM':float(length),'widthM':float(width),'meanLuma':float(l[lab==k].mean())})
rgba=np.dstack([np.clip(bestRGB*255+.5,0,255).astype(np.uint8),out.astype(np.uint8)*255]);cv2.imwrite(str(R/'northern-road-consensus-paint-private.png'),rgba)
cv2.imwrite(str(R/'northern-road-consensus-color-private.png'),np.dstack([np.clip(bestRGB*255+.5,0,255).astype(np.uint8),supported.astype(np.uint8)*255]))
np.savez_compressed(R/'northern-road-paint-grid-private.npz',X=X,Y=Y,Z=Z,paint=out,RGB=bestRGB,supported=supported,spacing=sp)
rep={'corroboratedRoadTexels':int(supported.sum()),'corroboratedRoadM2':float(supported.sum()*sp**2),'candidatePaintTexels':int(out.sum()),'candidatePaintM2':float(out.sum()*sp**2),'lineLikeComponents':components,'limits':'Two separated training images corroborate a color; current physical road depth visibility and neutral materials only. Thin high-contrast components are candidate road paint, not measured lane geometry; visual inspection and independent holdout required.'}
print(json.dumps(rep,indent=2));(R/'northern-road-consensus-paint-public.json').write_text(json.dumps(rep,indent=2))
