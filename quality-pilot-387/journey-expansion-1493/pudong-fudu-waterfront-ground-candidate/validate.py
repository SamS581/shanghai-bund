"""Actual upward-surface ray tests and plan/precision diagnostics, no Blender."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent;R=json.load(open(P/'fudu-waterfront-ground-public.json'))
S=np.load(P/'lower-platform-navigation-samples.npz');q=S['samplesXZ'];y=float(S['candidateY'])
def grid(meshes):
 tris=[]
 for file in meshes:
  d=np.load(P/file);t=d['vertices'][d['triangles']]
  ax=t[:,:,0];az=t[:,:,2];det=(ax[:,1]-ax[:,0])*(az[:,2]-az[:,0])-(ax[:,2]-ax[:,0])*(az[:,1]-az[:,0])
  t=t[np.abs(det)>1e-8];tris.extend(t.tolist())
 t=np.array(tris);g={}
 mn=np.floor(t[:,:,[0,2]].min(1)).astype(int);mx=np.floor(t[:,:,[0,2]].max(1)).astype(int)
 for i,(a,b) in enumerate(zip(mn,mx)):
  for x in range(a[0],b[0]+1):
   for z in range(a[1],b[1]+1):g.setdefault((x,z),[]).append(i)
 return t,g
def highest(p,t,g):
 ix=g.get(tuple(np.floor(p).astype(int)),[])
 if not ix:return None
 T=t[ix];A=T[:,0][:,[0,2]];U=T[:,1][:,[0,2]]-A;V=T[:,2][:,[0,2]]-A;D=p-A
 det=U[:,0]*V[:,1]-U[:,1]*V[:,0]
 u=(D[:,0]*V[:,1]-D[:,1]*V[:,0])/det;v=(U[:,0]*D[:,1]-U[:,1]*D[:,0])/det
 ok=(u>=-1e-5)&(v>=-1e-5)&(u+v<=1+1e-5)
 if not ok.any():return None
 yy=T[:,0,1]+u*(T[:,1,1]-T[:,0,1])+v*(T[:,2,1]-T[:,0,1])
 return float(yy[ok].max())
t,g=grid(['lower-platform-substrate.npz','lower-platform-stone-pavers.npz'])
vals=[highest(i,t,g)for i in q];hits=np.array([x for x in vals if x is not None]);error=y-hits
stats=dict(sampleCount=len(q),firstSurfaceHitCount=len(hits),within5cmCount=int((abs(error)<.05).sum()),within1cmCount=int((abs(error)<.01).sum()),maxAbsHeightErrorM=float(np.max(abs(error))),medianAbsHeightErrorM=float(np.median(abs(error))),candidateOnly=True)
assert len(hits)==len(q) and max(abs(error))<.051,stats
# Exact source nearest bank intervals were validated in build.py; check the
# current mesh files, non-degenerate triangles and finite precisely exported vertices.
res=[]
for f in P.glob('*.npz'):
 d=np.load(f)
 if not {'vertices','triangles','material_ids'}<=set(d.files):continue
 v=d['vertices'];t=d['triangles'];m=d['material_ids'];a=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)
 assert np.all(a>1e-8) and np.isfinite(v).all() and m.min()>=0 and m.max()<len(R['materials'])
 res.append(dict(mesh=f.name,vertices=len(v),triangles=len(t),minDoubleAreaM2=float(a.min()),finite=True))
out=dict(actualTriangleSurfaceAudit=stats,exportGeometry=res,status='Actual candidate mesh support only. Grade, material details, connector/access real-world conditions unverified. No continuous travel claim.',sourceIntervalLengthM=R['sourceSupportedHorizontalPlanM'],unmodeledTransitionM=R['unmodeledTransitionM'])
(P/'fudu-surface-validation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
