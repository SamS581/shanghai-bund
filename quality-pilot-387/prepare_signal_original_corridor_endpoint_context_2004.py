"""Fit visible endpoint promenade scenery from training-only near-ground
measurements. Retain the exact selected endpoint seam; beyond measured depth
range use clearly labeled short inferred visual continuation, not a walkable
route or surveyed railing."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-endpoint-context-training-private.npz');G=D['ground'];A,T,U,E=[D[k]for k in ('origin','tangent','cross','edge')]
old=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));V0=np.asarray(old['vertices']).reshape(-1,31,3)[-1];rail0=np.asarray(old['rail'])[-1]
# Use lower promenade mode rather than nearby raised steps: robust fit within
# bounded height about the selected measured seam, with per-camera support.
m=(G[:,3]>1)&(G[:,3]<18.5)&(abs(G[:,5])<.42)&(G[:,4]>E[0])&(G[:,4]<E[1])
x=G[m][:,[3,4]];z=G[m,5];assert len(z)>1000 and len(set(G[m,6]))>=4
B=np.c_[np.ones(len(x)),x];f=least_squares(lambda p:B@p-z,[0,0,0],loss='soft_l1',f_scale=.10,bounds=([-0.4,-.04,-.04],[.4,.04,.04])).x
res=z-B@f;outlier=np.abs(res)>.25;assert np.sum(~outlier)>1000
qualified=G[m][~outlier];observed=float(min(18.,np.percentile(qualified[:,3],99.8)));inferred=26.;L=observed+inferred;ss=np.linspace(0,L,int(np.ceil(L/.4))+1);cross=(V0-A)@U
# Preserve the seam exactly and gently transition to the fitted surface over
# the first 4m. Use last measured slope, do not extrapolate height drift forever.
dist=np.minimum(ss,observed);V=A+ss[:,None,None]*T+cross[None,:,None]*U;V[:,:,2]=A[2]+f[0]+f[1]*dist[:,None]+f[2]*cross[None,:]
blend=np.clip(1-ss/4.,0,1);V+=blend[:,None,None]*(V0-V[0])[None,:,:]
assert np.max(np.linalg.norm(V[0]-V0,axis=1))<1e-8
F=[[i*31+j,i*31+j+1,(i+1)*31+j+1,(i+1)*31+j]for i in range(len(ss)-1)for j in range(30)]
S,M=np.meshgrid(ss,np.linspace(0,1,31),indexing='ij');uv=np.stack([S/L,1-M],-1);metric=np.stack([S,M*(E[1]-E[0])],-1)
rLat=(rail0-A)@U;rail=A+ss[:,None]*T+rLat*U;rail[:,2]=A[2]+f[0]+f[1]*dist+f[2]*rLat;rail+=blend[:,None]*(rail0-rail[0])
F0=np.asarray(F)[:,::-1];vv=V.reshape(-1,3);nn=np.cross(vv[F0[:,1]]-vv[F0[:,0]],vv[F0[:,2]]-vv[F0[:,0]]);norm=nn[:,2]/np.linalg.norm(nn,axis=1).clip(1e-9);assert min(norm)>.85
rec=dict(stationStart=old['stationEnd'],stationEnd=old['stationEnd']+L,physicalContextLengthM=L,sourceSupportedAlongExtentM=observed,inferredContextBeyondM=inferred,vertices=vv.tolist(),faces=F,uv=uv.reshape(-1,2).tolist(),metricUV=metric.reshape(-1,2).tolist(),shore=V[:,0].tolist(),landedge=V[:,-1].tolist(),rail=rail.tolist(),fitPoints=len(z),qualifiedFitPoints=len(qualified),sourceGroundViews=len(set(G[m,6])),medianResidualM=float(np.median(abs(res))),seamResidualM=float(np.max(np.linalg.norm(V[0]-V0,axis=1))),minimumFaceNormalZ=float(min(norm)),limits='Visible scenery only beyond end of 490m route; 18m-near ground fit with substantial lateral gaps, further 26m bounded inferred extension. No surveyed extra railing, walkable route, or missing exact stairs claimed.')
(R/'original-corridor-endpoint-context-refined-deck-private.json').write_text(json.dumps(rec,separators=(',',':')));print({k:v for k,v in rec.items()if k not in ('vertices','faces','uv','metricUV','shore','landedge','rail')},flush=True)
