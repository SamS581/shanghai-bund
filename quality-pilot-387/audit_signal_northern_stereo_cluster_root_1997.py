"""Audit root candidates and actual road/terrain support for a source-
constrained shrub/tree trial; do not place geometry without safe support."""
from pathlib import Path
import bpy,numpy as np,json
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=np.load(R/'northern-stereo-main-cluster-private.npz');p=D['points'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();root=D['rootXZ'];rows=[]
for dx in np.arange(-1.2,1.201,.4):
 for dz in np.arange(-1.2,1.201,.4):
  x,z=root+[dx,dz];start=Vector((x,-z,max(p[:,1])+1));hits=[]
  for j in range(20):
   hit,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=15)
   if not hit:break
   mat=None
   if o.type=='MESH' and 0<=ix<len(o.data.polygons):
    mi=o.data.polygons[ix].material_index
    if mi<len(o.data.materials)and o.data.materials[mi]:mat=o.data.materials[mi].name
   if n.z>.65:hits.append({'height':float(l.z),'object':o.name,'material':mat})
   start=l+Vector((0,0,-.035))
  if hits:rows.append({'xz':[float(x),float(z)],'relativeOffsetM':float(np.hypot(dx,dz)),'hits':hits})
print('Root support',len(rows),'top material counts',{},flush=True)
from collections import Counter
print(Counter((x['hits'][0]['object'],x['hits'][0]['material'])for x in rows),flush=True)
(R/'northern-stereo-cluster-root-private.json').write_text(json.dumps(rows,indent=2))
(R/'northern-stereo-cluster-root-public.json').write_text(json.dumps({'limits':'Actual 49-ray root neighborhood support audit; inferred root placement, not measured tree root.','supportedRays':len(rows),'topMaterialCounts':{str(k):v for k,v in Counter((x['hits'][0]['object'],x['hits'][0]['material'])for x in rows).items()}},indent=2))
