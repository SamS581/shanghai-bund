"""Inspect actual loaded physical scene geometry and object transforms,
not a new vegetation measurement. Source-sparse lower plaza trees are
separate from the dense northern/central canopy and road vegetation."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';d.mkdir(exist_ok=True)
rows=[]
for o in bpy.data.objects:
 if o.hide_render:continue
 name=o.name.lower()
 if not any(w in name for w in ['tree','canopy','foliage','branch','trunk','leaf','botan','vegetation']):continue
 if not hasattr(o,'bound_box'):continue
 if o.instance_type=='COLLECTION' and o.instance_collection:
  coll=o.instance_collection;off=coll.instance_offset;points=[]
  for ob in coll.all_objects:
   if ob.type!='MESH':continue
   for v in ob.bound_box:points.append(tuple(o.matrix_world@(ob.matrix_world@Vector(v)-off)))
  P=np.array(points) if points else np.array([tuple(o.location)])
 else:P=np.array([tuple(o.matrix_world@Vector(v)) for v in o.bound_box])
 mins=P.min(0);maxs=P.max(0)
 # Blender axes x,-world z,height; world coordinate bounds.
 lo=[float(mins[0]),float(mins[2]),float(-maxs[1])];hi=[float(maxs[0]),float(maxs[2]),float(-mins[1])]
 if hi[2]<130 or lo[2]>310 or hi[0]<-40 or lo[0]>65:continue
 rows.append({'name':o.name,'type':o.type,'boundsWorldM':[lo,hi],'locationWorldM':[o.location.x,o.location.z,-o.location.y],'meshVertices':len(o.data.vertices) if o.type=='MESH' else 0,'dataName':o.data.name if o.data else None,'instanceCollection':o.instance_collection.name if o.instance_collection else None,'scale':list(o.scale)})
(d/'objects-private.json').write_text(json.dumps(rows,indent=2));print('876 southern vegetation objects',len(rows),flush=True)
