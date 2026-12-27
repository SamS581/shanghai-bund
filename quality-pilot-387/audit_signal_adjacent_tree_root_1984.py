"""Source-near crown root candidates on physical ground; find non-road
planting support or existing tree stem, do not put trunk in carriageway."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();out=[]
for x in np.arange(201,212,.5):
 for z in np.arange(569,582,.5):
  start=Vector((x,-z,-3.0));h,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=8)
  if not h or n.z<.65:continue
  m=None
  try:me=o.evaluated_get(deps).data;m=me.materials[me.polygons[ix].material_index].name
  except:pass
  out.append({'mapXZ':[float(x),float(z)],'groundM':float(l.z),'object':o.name,'material':m})
cnt={}
for q in out:
 k=(q['object'],q['material']);cnt[k]=cnt.get(k,0)+1
print('ROOT CANDIDATE MATERIALS',cnt,flush=True)
(O/'adjacent-tree-root-audit-private.json').write_text(json.dumps(out,indent=2))
