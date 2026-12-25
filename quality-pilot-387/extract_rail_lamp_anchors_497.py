"""Extract the existing scene geometry's lamp pole bounds (not camera poses)."""
import bpy,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('lamp pole'):continue
 b=[o.matrix_world@Vector(v) for v in o.bound_box]
 rows.append({'name':o.name,'lo':[min(v[i] for v in b) for i in range(3)],'hi':[max(v[i] for v in b) for i in range(3)]})
(p/'rail-lamp-anchors-497.json').write_text(json.dumps(rows,indent=2))
