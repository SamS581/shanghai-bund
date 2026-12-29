"""Generate bounded inferred leaf geometry on existing source-supported
canopy surface near the final sixth region. Source crown geometry and
observed color inform placement; individual leaf shape/optical albedo are
synthetic broadleaf proxies, not measured tree species or recovered leaves."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-future-canopy-hull-private.npz');V=D['world'];F=D['faces'];G=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));W=np.asarray(G['vertices']).reshape(-1,31,3);ss=np.linspace(G['stationStart'],G['stationEnd'],len(W));p=V[F].mean(1);dist,ix=cKDTree(W[:,15,:2]).query(p[:,:2]);s=ss[ix]
cross=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);area=np.linalg.norm(cross,axis=1)*.5;valid=(s>450)&(dist<35)&(area>1e-5);idx=np.flatnonzero(valid);assert len(idx)>1000
rng=np.random.default_rng(1250);n=72000;t=rng.choice(idx,n,p=area[idx]/area[idx].sum());b=rng.uniform(size=(n,2));rev=b.sum(1)>1;b[rev]=1-b[rev];bary=np.c_[1-b.sum(1),b];center=np.sum(V[F[t]]*bary[:,:,None],axis=1)
normal=cross[t]/np.linalg.norm(cross[t],axis=1,keepdims=True).clip(1e-7)
# Randomized tangents and offset from the bounded source-aware surface.
normal*=rng.choice([-1.,1.],n,p=[.15,.85])[:,None];rand=rng.normal(size=(n,3));long=np.cross(normal,rand);long/=np.linalg.norm(long,axis=1,keepdims=True).clip(1e-7);tilt=rng.uniform(-.45,.45,n);long=long*np.cos(tilt)[:,None]+normal*np.sin(tilt)[:,None];short=np.cross(normal,long);short/=np.linalg.norm(short,axis=1,keepdims=True).clip(1e-7);center+=normal*rng.uniform(.015,.13,n)[:,None]
L=rng.uniform(.070,.155,n);w=L*rng.uniform(.32,.54,n);curve=rng.uniform(.02,.11,n)*L;v=np.stack([center-long*L[:,None]*.5,center+short*w[:,None]*.5,center+long*L[:,None]*.5,center-short*w[:,None]*.5,center+normal*curve[:,None]],axis=1)
faces=np.tile(np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]],np.int32),(n,1))+np.repeat(np.arange(n,dtype=np.int32)*5,4)[:,None]
rgb=np.sum(D['color'][F[t]].astype(np.float32)/255*bary[:,:,None],axis=1);hue=rgb/np.maximum(rgb.mean(1,keepdims=True),.04);hue=np.clip(hue,.45,1.8);base=np.array([.055,.084,.025]);C=np.clip((.65*base+.35*hue*base)*rng.uniform(.68,1.45,n)[:,None],.008,.23).astype(np.float32);col=np.repeat(C,5,axis=0)
np.savez_compressed(R/'original-corridor-sixth-canopy-leaf-surface-private.npz',world=v.reshape(-1,3).astype(np.float32),faces=faces,color=col,coreFaceIndices=idx)
rec=dict(leaves=n,leafTriangles=len(faces),sourceHullSurfaceM2=float(area[idx].sum()),coreFaces=len(idx),maximumAddedOffsetM=.13,leafLengthRangeM=[.07,.155],limits='Approximate synthetic broadleaf surfaces sampled from source-supported crown geometry, inferred albedo and fine appearance; no identity/species/exact-leaf claim.')
(R/'original-corridor-sixth-canopy-leaf-surface-metrics-private.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
