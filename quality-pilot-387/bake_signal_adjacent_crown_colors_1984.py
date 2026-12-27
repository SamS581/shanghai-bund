"""Bounded common-world canopy color samples from actual training views.
Reject non-foliage, depth-incompatible and strongly disagreeing samples;
nearest observed color only as explicit inferred interior variation. Data
used for relative material color, not emissive projected pixels."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.spatial import cKDTree
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K']
H=np.load(O/'adjacent-roadside-crown-hull-private.npz');P=H['points'];width=450;height=300
samples=np.full((len(P),6,3),np.nan,np.float32);valid=np.zeros((len(P),6),bool)
for j,i in enumerate([62,63,65,67,68,69]):
 a=(P-C[i])@A.T;depth=a[:,2];uv=np.rint((a[:,:2]/np.maximum(depth[:,None],1e-4)*K[0,0]+K[:2,2])/4).astype(int);on=(depth>0)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
 u=uv[on];d=depth[on];idx=u[:,1]*width+u[:,0]
 dm=np.full(width*height,1e6,np.float32);np.minimum.at(dm,idx,d);dm=dm.reshape(height,width)
 # Use dilated nearest depth to ensure a projecting interior voxel is
 # not labeled visible when a neighboring closer surface covers pixel.
 dm=cv2.erode(dm,np.ones((3,3),np.uint8));z=dm[u[:,1],u[:,0]];near=d-z<.95
 rgb=cv2.cvtColor(cv2.imread(str(O/f'local-canopy-source{i}-private.jpg')),cv2.COLOR_BGR2RGB);rgb=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA);col=rgb[u[:,1],u[:,0]].astype(float);r,g,b=col.T;L=col@np.array([.2126,.7152,.0722]);fol=(g>r*.96)&(g>b*1.1)&(L>6)&(L<122)
 ids=np.where(on)[0][near&fol];samples[ids,j]=col[near&fol];valid[ids,j]=True
 print(i,'visible color samples',len(ids))
# Robust agreement on near boundary: color channels close enough with
# moderate natural brightness variation. Reject localized glare.
count=valid.sum(1);med=np.nanmedian(samples,axis=1);dev=np.nanmedian(np.abs(samples-med[:,None,:]),axis=(1,2));agree=(count>=2)&(dev<24)&np.isfinite(med).all(1)
assert agree.sum()>200,(agree.sum(),np.bincount(count))
nn=cKDTree(P[agree]);dist,idx=nn.query(P,k=1);rgb=med[agree][idx]
# Use world-material relative variation, approximate physically shaded
# reflectance. Convert to linear, normalize source median luminance to
# target muted olive pigment; cap extreme highlights and preserve hue.
f=np.clip(rgb/255.,0,1);lin=np.where(f<=.04045,f/12.92,((f+.055)/1.055)**2.4);L=lin@np.array([.2126,.7152,.0722]);L0=float(np.median(L[agree]));al=np.clip(.065*(L/max(L0,.003))**.56,.018,.17);ch=np.clip(lin/np.maximum(L[:,None],.004),.04,2.1);col=np.clip(al[:,None]*(.18+.82*ch),.004,.25)
np.savez_compressed(O/'adjacent-roadside-crown-relative-colors-private.npz',points=P,albedo=col,observed=agree,nearestObservedDistanceM=dist)
rep={'limits':'Multi-source color on visual-hull boundary, nearest observed color is inferred interior variation. Captured dusk radiance normalized to bounded physical relative albedo. Not measured leaf reflectance.','points':len(P),'independentViewColorCount':int(agree.sum()),'coverage':float(agree.mean()),'medianInferredDistanceM':float(np.median(dist[~agree])),'sourceMedianLinearLum':L0,'p05p95Albedo':np.quantile(col,[.05,.95],axis=0).tolist(),'perSourceVisibleCounts':valid.sum(0).tolist()}
(O/'adjacent-roadside-crown-relative-colors-public.json').write_text(json.dumps(rep,indent=2));print(rep)
