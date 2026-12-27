import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';P=J/'signal-night-calibrated-1934';r=json.load(open(P/'night-manual-landmarks-public.json'));s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();out=[]
for q in r['poses']:
 x,_,z=q['cameraCentreXYZ'];a=Vector((x,-z,16));d=Vector((0,0,-1));hits=[]
 for o in s.objects:
  if o.type!='MESH'or o.hide_render or not any(k in o.name.lower()for k in ['deck','promenade','pavement','terrain','ground','slab']):continue
  iv=o.matrix_world.inverted();ok,k,no,ix=o.ray_cast(iv@a,iv.to_3x3()@d,distance=80)
  if ok:hits.append((float((o.matrix_world@k).z),o.name))
 hits.sort(reverse=True);out.append({'file':q['file'],'hits':hits[:8]})
(P/'night-ground-audit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
