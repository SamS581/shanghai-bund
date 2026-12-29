"""Inferred fine broadleaf facets around independently corroborated measured
canopy cells. These are spatially source-constrained leaf approximations,
not reconstructed individual leaves or tree species. No pasted photo texture.
"""
import json,numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-middle-canopy-cells-private.npz');P=D['world'];ok=(D['views']>=3)&(D['heightAboveDeckEdgeM']>2.4)&(D['heightAboveDeckEdgeM']<15)&(D['lateralFromEdgeM']>-.6)&(D['station']<248)
S=P[ok];cols=D['rgb'][ok].astype(float)/255.;assert len(S)>3000;rng=np.random.default_rng(1294);tree=cKDTree(S);_,ix=tree.query(S,k=12);delta=S[ix]-S[:,None,:];cov=np.einsum('nki,nkj->nij',delta,delta);w,v=np.linalg.eigh(cov);normal=v[:,:,0]
# Position 5–8 small curled leaves per measured cell. Each origin is bounded
# within 0.12m of source support and do not add leaf geometry above unobserved gaps.
nleaf=7;I=np.repeat(np.arange(len(S)),nleaf);N=normal[I];jitter=rng.normal(0,.035,(len(I),3));length=np.linalg.norm(jitter,axis=1);jitter*=np.minimum(1,.105/np.maximum(length,1.e-9))[:,None];pos=S[I]+jitter
N=N+rng.normal(0,.65,N.shape);N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1.e-6);d=rng.normal(size=N.shape);d-=N*(d*N).sum(1)[:,None];d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1.e-6);side=np.cross(N,d);L=rng.uniform(.065,.15,len(I))[:,None];W=L*rng.uniform(.40,.72,len(I))[:,None];lift=N*rng.uniform(.003,.013,len(I))[:,None];V=np.stack([pos-d*L*.5,pos-d*L*.10+side*W*.5,pos+d*L*.5,pos-d*L*.10-side*W*.5,pos+lift],1).reshape(-1,3);a=np.arange(len(I))*5;F=(a[:,None,None]+np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])[None]).reshape(-1,3)
srgb=cols[I];lin=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
# Source RGB already contains dusk shadows. Use a deliberately bounded
# reflectance proxy, preserve warm observed hue and relative variation, do
# not emit light or force a bright green palette. This is not measured albedo.
gain=rng.uniform(2.0,3.2,len(I))[:,None];rgb=np.clip(lin*gain,.005,.22)
D0=cKDTree(S).query(pos)[0];assert D0.max()<.11;assert len(F)<400000
np.savez_compressed(R/'original-corridor-middle-source-leaf-facets-private.npz',vertices=V.astype(np.float32),faces=F.astype(np.int32),rgb=np.repeat(rgb,5,axis=0).astype(np.float32))
report=dict(corroboratedSourceCells=len(S),medianViews=float(np.median(D['views'][ok])),modeledLeafCount=len(I),triangles=len(F),maxOriginDistanceM=float(D0.max()),medianReflectanceProxyRGB=np.median(rgb,axis=0).tolist(),maximumLeafLengthM=float(L.max()),limits='Inferred thin broadleaf geometry, 7 facets per measured source cell, not actual individual species/leaves; bounded color reflectance approximation from dark warm source photos, physically shaded only. No selection until actual source and walking views.')
(R/'original-corridor-middle-source-leaf-facets-audit-private.json').write_text(json.dumps(report,indent=2));print(report)
