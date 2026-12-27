import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-reference-ranges-1821';O.mkdir(exist_ok=True)
bpy.context.view_layer.update();s=bpy.context.scene
def cv(v):return [float(v[0]),float(v[2]),float(-v[1])]
rows=[]
for o in s.objects:
 if o.type=='LIGHT':
  d=o.data;rows.append({'name':o.name,'kind':d.type,'locationXYZ':cv(o.matrix_world.translation),'energy':d.energy,'color':list(d.color),'hidden':o.hide_render,'size':getattr(d,'size',None),'radius':getattr(d,'shadow_soft_size',None),'spotSize':getattr(d,'spot_size',None)})
meshes=[]
for o in s.objects:
 if o.type=='MESH' and any(t in o.name.lower()for t in ['lamp','lantern','light','mast','streetlight','flood']):
  v=[cv(o.matrix_world@__import__('mathutils').Vector(x)) for x in o.bound_box];mn=np.min(v,0);mx=np.max(v,0)
  if mx[0]>160 and mn[0]<300 and mx[2]>465 and mn[2]<650:meshes.append({'name':o.name,'boundsXYZ':[mn.tolist(),mx.tolist()],'hidden':o.hide_render,'faces':len(o.data.polygons),'materialNames':[m.name for m in o.data.materials if m]})
world=s.world;report={'lights':rows,'localFixtureObjects':meshes,'viewTransform':s.view_settings.view_transform,'exposure':s.view_settings.exposure,'worldNodes':[(n.name,n.bl_idname)for n in world.node_tree.nodes]if world.use_nodes else []}
(O/'night-light-audit-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
