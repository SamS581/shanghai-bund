"""Inspect existing hedge geometry/material and identify replaceable segments."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'central-garden-737';rows=[]
for o in bpy.data.objects:
 if 'hedge' not in o.name.lower() and 'shrub' not in o.name.lower():continue
 if o.type=='MESH':
  V=np.array([o.matrix_world@Vector(v) for v in o.bound_box]);row={'name':o.name,'type':o.type,'hidden':o.hide_render,'worldBounds':[V.min(0).tolist(),V.max(0).tolist()],'verts':len(o.data.vertices),'faces':len(o.data.polygons),'materials':[m.name for m in o.data.materials if m]}
 else:row={'name':o.name,'type':o.type,'hidden':o.hide_render}
 rows.append(row)
(d/'hedge-inventory-741-private.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
