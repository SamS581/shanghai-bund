"""Native lower plaza training appearance: separated-view consensus, current
geometry and diagnostic alternate projection. Unknown pixels transparent."""
import numpy as np,cv2,json,itertools
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];G=np.load(O/'curb-extension-visibility-refined-private.npz')
x,z=G['gridX'],G['gridZ'];shape=x.shape;rows=list(G['rows']);spacing=float(G['spacing']);actual=G['actualHeight'];kind=G['materialKind'];reports={}
ims={i:cv2.imread(str(O/f'lower-plaza-training{i}-native-private.jpg')).astype(np.float32)/255 for i in rows}
for a,mode in enumerate(['actual','alternate']):
 Y=actual.ravel() if a==0 else np.full(x.size,float(G['alternateHeight']));P=np.c_[x.ravel(),Y,z.ravel()]
 colors=[];valid=[];weights=[]
 for b,i in enumerate(rows):
  q=(P-C[i])@A.T;uv=q@K.T;uv=uv[:,:2]/uv[:,2:3];u=np.nan_to_num(uv[:,0],nan=-1).astype(np.float32).reshape(shape);v=np.nan_to_num(uv[:,1],nan=-1).astype(np.float32).reshape(shape)
  c=cv2.remap(ims[i],u,v,cv2.INTER_LINEAR).reshape(-1,3);ok=G['visibility'][a,b].ravel().copy() & (c.max(1)-c.min(1)<.22)&(c.mean(1)>.15)&(c.mean(1)<.86)
  # More nearly downward views and shorter distance have higher confidence.
  dist=np.linalg.norm(P-C[i],axis=1);ang=np.maximum(0,(C[i,1]-P[:,1])/np.maximum(dist,1.e-3));weight=np.nan_to_num(ang**1.4/np.maximum(dist,1.))
  colors.append(c);valid.append(ok);weights.append(weight)
 colors=np.array(colors);valid=np.array(valid);weights=np.array(weights)
 # Select the most corroborated color cluster, requiring two camera
 # centers at least 1.3m apart. Unknown/occluded and outlier samples excluded.
 bestN=np.zeros(x.size,int);bestW=np.zeros(x.size,np.float32);bestRGB=np.zeros((x.size,3),np.float32);bestDiff=np.ones(x.size,np.float32)
 for a0,b0 in itertools.combinations(range(len(rows)),2):
  if np.linalg.norm(C[rows[a0]]-C[rows[b0]])<1.3:continue
  d=np.abs(colors[a0]-colors[b0]).mean(1);ok=valid[a0]&valid[b0]&(d<.065)
  mid=(colors[a0]+colors[b0])*.5;compat=valid&(np.abs(colors-mid[None]).mean(2)<.066);num=compat.sum(0);w=weights*compat;ws=w.sum(0)
  rgb=(w[:,:,None]*colors).sum(0)/np.maximum(ws[:,None],1e-8)
  sel=ok&((num>bestN)|((num==bestN)&(ws>bestW)))
  bestN[sel]=num[sel];bestW[sel]=ws[sel];bestRGB[sel]=rgb[sel];bestDiff[sel]=d[sel]
 support=(bestN>=2).reshape(shape);rgb=bestRGB.reshape((*shape,3))
 # Only close tiny pinholes (≤1 pixel) for antialiasing; opacity remains zero
 # in all unobserved regions. Remove isolated noisy dots without inventing texels.
 n=cv2.filter2D(support.astype(np.uint8),-1,np.ones((3,3),np.uint8));survive=support&(n>=3)
 alpha=survive.astype(np.uint8)*255;rgba=np.dstack([np.clip(rgb*255+.5,0,255).astype(np.uint8),alpha]);cv2.imwrite(str(O/f'curb-extension-{mode}-observed-private.png'),rgba)
 counts={str(i):int(((bestN==i).reshape(shape)&survive).sum())for i in range(2,len(rows)+1)}
 rec={'supportedTexels':int(survive.sum()),'supportedAreaM2':float(survive.sum()*spacing**2),'independentConsensusCounts':counts,'medianSeedPairRGBDifference':float(np.median(bestDiff.reshape(shape)[survive])) if survive.any() else None,'atlasWidthHeight':[shape[1],shape[0]]}
 reports[mode]=rec;print(mode,rec,flush=True)
(O/'curb-extension-consensus-public.json').write_text(json.dumps({'limits':'Calibrated source appearance, ray visibility, color consistency and camera separation; photometric alternate height is not measured geometry. Moving/uncorroborated regions remain transparent.','modes':reports},indent=2))
