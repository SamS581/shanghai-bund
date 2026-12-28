"""Actual scene ray audit of fixed neutral source-region pixels: identify
which materials physically render the lower plaza before retile operations."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'local-canopy-calibrated-private.npz');P=np.load(R/'lower-plaza-visible-material-probes-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();res={}
def W(v):return Vector((v[0],-v[2],v[1]))
for i in (64,66):
 c=W(C[i]);u=P[f'uv{i}'];dirs=(np.c_[u,np.ones(len(u))]@np.linalg.inv(K).T)@A;counts=collections.Counter()
 for d in dirs:
  hit,l,n,k,o,ma=s.ray_cast(deps,c,W(d).normalized(),distance=500)
  if not hit:counts[('no hit','')]+=1;continue
  mat=''
  if o.type=='MESH' and 0<=k<len(o.data.polygons):
   j=o.data.polygons[k].material_index;ma=o.data.materials[j]if j<len(o.data.materials)else None;mat=ma.name if ma else ''
  counts[(o.name,mat)]+=1
 rows=[{'object':o,'material':m,'count':n}for (o,m),n in counts.most_common(30)];res[str(i)]=rows
 print(i,[(x['object'],x['material'],x['count'])for x in rows[:10]],flush=True)
(R/'lower-plaza-actual-visible-materials-private.json').write_text(json.dumps(res,indent=2))
