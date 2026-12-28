"""Ground and walking clearance for new actual sparse foliage observations.
The bounded halo remains inferred; no floating foliage is generated."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';q=np.load(R/'northern-canopy-stereo-private.npz');P=q['points'];H=q['supportedHull'];C=np.load(R/'northern-canopy-training-cameras-private.npz')['C'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();a=C[:-1][:,[0,2]];d=C[1:][:,[0,2]]-a
def pathdist(p):
 x=p[[0,2]];t=np.clip(((x-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-x,axis=1)))
def ground(p):
 start=Vector((p[0],-p[2],p[1]+.1));out=[]
 for j in range(20):
  hit,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=15)
  if not hit:break
  if n.z>.65 and l.z<p[1]-.2:out.append({'height':float(l.z),'object':o.name,'surfaceNormalZ':float(n.z)})
  start=l+Vector((0,0,-.03))
 return out
rows=[];pub=[]
for i,p in enumerate(P):
 g=ground(p);dist=pathdist(p);rows.append({'index':i,'point':p.tolist(),'support':g,'nearestRouteM':dist})
 pub.append({'index':i,'groundHitCount':len(g),'topSupport':g[0]['object']if g else None,'heightAboveTopM':float(p[1]-g[0]['height'])if g else None,'nearestRouteM':dist})
 print(pub[-1],flush=True)
(R/'northern-canopy-stereo-ground-private.json').write_text(json.dumps(rows,indent=2));(R/'northern-canopy-stereo-ground-public.json').write_text(json.dumps({'limits':'Sparse stereo point ground and route clearance audit, not exact tree root. Candidate must be supported and outside walk corridor before geometry.','points':pub},indent=2))
