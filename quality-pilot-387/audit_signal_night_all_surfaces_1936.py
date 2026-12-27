import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';P=J/'signal-night-calibrated-1934';r=json.load(open(P/'night-manual-groundconstrained-public.json'));s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();out=[]
for q in r['poses']:
 x,_,z=q['cameraCentreXYZ'];origin=Vector((x,-z,24));d=Vector((0,0,-1));hits=[]
 for k in range(18):
  ok,p,no,face,obj,mat=s.ray_cast(dg,origin,d,distance=80)
  if not ok:break
  hits.append({'object':obj.name,'z':p.z,'hiddenRender':obj.hide_render,'normalZ':no.z});origin=p+d*.015
 out.append({'file':q['file'],'hits':hits})
(P/'night-all-surface-ray-audit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
