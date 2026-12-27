"""Read-only actual scene mesh audit near the triangulated distant tower; report overlapping bounds."""
import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-construction-1951'
p=json.load(open(O/'construction-tower-fit-public.json'))['constrainedVerticalVisibleFace'];C=np.array(p['centerXYZ']);X=np.array([C[0],-C[2],C[1]]);out=[]
for ob in bpy.context.scene.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 box=np.array([tuple(ob.matrix_world@__import__('mathutils').Vector(v)) for v in ob.bound_box]);lo=box.min(0);hi=box.max(0);near=np.linalg.norm(np.maximum(np.maximum(lo[:2]-X[:2],X[:2]-hi[:2]),0))
 if near<120:
  out.append({'name':ob.name,'boundsWorld': [lo.tolist(),hi.tolist()],'distanceToTowerXY':float(near),'faces':len(ob.data.polygons),'materialNames':[m.name for m in ob.data.materials if m]})
out.sort(key=lambda a:a['distanceToTowerXY'])
(O/'construction-near-context-public.json').write_text(json.dumps(out,indent=2));print([(x['name'],x['distanceToTowerXY'],x['boundsWorld']) for x in out[:18]])
