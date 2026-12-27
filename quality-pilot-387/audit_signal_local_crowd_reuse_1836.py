"""Audit existing rights-verified anonymous visitor asset instances and world positions.
Do not create new asset copies or infer identities; determine potential physical support only.
"""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-local-crowd-audit-1836';O.mkdir(exist_ok=True);bpy.context.view_layer.update()
s=bpy.context.scene
def xyz(v):return [float(v[0]),float(v[2]),float(-v[1])]
rep=[]
for ob in s.objects:
 if any(t in ob.name.lower() for t in ['visitor','crowd','pedestrian','standing person','seated person','anonymous','scan person','human']):
  q={'name':ob.name,'type':ob.type,'parent':ob.parent.name if ob.parent else None,'positionXYZ':xyz(ob.matrix_world.translation),'hiddenRender':ob.hide_render,'children':len(ob.children),'instanceType':ob.instance_type,'instanceCollection':ob.instance_collection.name if ob.instance_collection else None}
  if ob.type=='MESH':q['faces']=len(ob.data.polygons)
  if ob.type in ['MESH','EMPTY']:q['sizeXYZ']=[float(ob.dimensions[0]),float(ob.dimensions[2]),float(ob.dimensions[1])]
  rep.append(q)
(O/'crowd-audit-public.json').write_text(json.dumps(rep,indent=2));print('crowd-related objects',len(rep));print(json.dumps(rep[:30],indent=2))
