"""Read-only anonymous scene population inventory, including collection
instances that are visually present but not individual scene mesh objects."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();out=[]
for inst in deps.object_instances:
 o=inst.object
 if not o or o.type!='MESH':continue
 n=o.name
 if not ('HSRD' in n or 'visitor' in n.lower() or 'HSR' in n):continue
 V=np.asarray([tuple(inst.matrix_world@Vector(v))for v in o.bound_box]);a,b=V.min(0),V.max(0);out.append(dict(object=n,instance=bool(inst.is_instance),parent=inst.parent.name if inst.parent else None,mesh=o.data.name,bounds=[a.tolist(),b.tolist()],center=((a+b)/2).tolist(),faces=len(o.data.polygons)))
# Empty collection instancers and their source collections.
empties=[]
for o in s.objects:
 if o.type=='EMPTY' and o.instance_type=='COLLECTION' and o.instance_collection:
  empties.append(dict(name=o.name,collection=o.instance_collection.name,location=list(o.matrix_world.translation),rotation=list(o.rotation_euler),scale=list(o.scale),hideRender=bool(o.hide_render),collectionObjects=[x.name for x in o.instance_collection.objects]))
(R/'night-crowd-instance-layout-audit-private.json').write_text(json.dumps(dict(instances=out,empties=empties),indent=2));print('instances',len(out),'empties',len(empties),flush=True)
