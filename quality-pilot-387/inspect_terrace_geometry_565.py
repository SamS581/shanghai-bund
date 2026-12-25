import bpy,json,numpy as np
from pathlib import Path
out=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 n=o.name
 if not n.startswith(('photographic paving band','continuous physical seawall','continuous photo-guided stone river rail curb','solid continuous rail cap','steel tension wire','leaning steel post','stone','lamp','observed stone','physical walkway','promenade','measured pier')):continue
 # Bounding-box only, then read actual verts if spatial overlap.
 v=np.array([list(o.matrix_world@bpy.mathutils.Vector(b)) for b in o.bound_box]) if False else np.array([list(o.matrix_world@x.co) for x in o.data.vertices])
 if v.size and v[:,1].max()>=55 and v[:,1].min()<=95 and v[:,0].max()>=5.5 and v[:,0].min()<=13:
  out.append({'name':n,'vertices':len(v),'faces':len(o.data.polygons),'min':v.min(0).tolist(),'max':v.max(0).tolist(),'materials':[m.name if m else None for m in o.data.materials],'uvs':[u.name for u in o.data.uv_layers]})
print(json.dumps(out,indent=2));Path('quality-pilot-387/terrace-565-inventory-private.json').write_text(json.dumps(out,indent=2))
