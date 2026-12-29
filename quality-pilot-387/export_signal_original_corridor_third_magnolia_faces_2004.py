"""Read actual mapped tower face geometry and material assignments from
selected scene for source-local treatment. Never replace location from
uncertain long-distance triangulation."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';o=bpy.data.objects.get('solid north context 442978949');assert o and o.type=='MESH';f=[]
for p in o.data.polygons:
 mat=o.data.materials[p.material_index].name if p.material_index<len(o.data.materials) else None
 f.append(dict(index=p.index,vertices=[list(o.matrix_world@o.data.vertices[i].co)for i in p.vertices],material=mat,normal=list(o.matrix_world.to_quaternion()@p.normal),uv=[list(o.data.uv_layers.active.data[i].uv)for i in p.loop_indices]if o.data.uv_layers.active else None))
(R/'original-corridor-third-magnolia-existing-faces-private.json').write_text(json.dumps(f,indent=2));print('Mapped Magnolia physical faces',len(f),'materials',set(q['material']for q in f),flush=True)
