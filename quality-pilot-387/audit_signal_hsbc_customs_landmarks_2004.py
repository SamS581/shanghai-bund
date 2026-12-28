"""Read-only existing historic facade and dome/tower geometry inventory
for fitting a licensed external source appearance. No private source images."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';d={}
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render or not (o.name.startswith('landmark 178407325') or o.name.startswith('landmark 178407318')):continue
 if not len(o.data.vertices):continue
 V=np.asarray([tuple(o.matrix_world@v.co)for v in o.data.vertices]);materials=[]
 for m in o.data.materials:
  if m:materials.append(dict(name=m.name,images=[n.image.name for n in m.node_tree.nodes if n.type=='TEX_IMAGE'and n.image] if m.use_nodes else []))
 d[o.name]=dict(vertices=len(V),faces=len(o.data.polygons),bounds=[V.min(0).tolist(),V.max(0).tolist()],materials=materials)
 print(o.name,len(V),np.round(V.min(0),1),np.round(V.max(0),1),[m['name']for m in materials])
(R/'hsbc-customs-landmark-audit-private.json').write_text(json.dumps(d,indent=2))
