"""Actual first-hit and layer audit under Pearl tower before elevated
ground material replacement; no render changes."""
import bpy,json
from pathlib import Path
from mathutils import Vector
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();p=Path.cwd()/'quality-pilot-387/journey-expansion-1493/elevated-city-1506';rows=[]
for x,z in [(800,-250),(830,-300),(850,-350),(900,-320),(950,-250),(930,-200),(850,-180),(780,-300),(920,-120)]:
 P=Vector((x,-z,250));D=Vector((0,0,-1));hits=[]
 for j in range(10):
  ok,pt,n,idx,o,_=s.ray_cast(dg,P,D,distance=600)
  if not ok:break
  mat=None
  try:mat=o.data.materials[o.data.polygons[idx].material_index].name
  except:pass
  hits.append({'object':o.name,'y':float(pt.z),'material':mat,'hiddenRender':o.hide_render});P=pt+D*.025
 rows.append({'xz':[x,z],'hits':hits})
(p/'pearl-ground-layers-1514-public.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
