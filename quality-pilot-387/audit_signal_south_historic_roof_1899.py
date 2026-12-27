"""Inspect the actual current scene ray intersections for the photographed historic roofs."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-historic-roof-1898';r=json.load(open(O/'historic-roof-fit-public.json'));cams={q['row']:q for q in json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'))['views']}
scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();x=[]
for name,fit in r['fits'].items():
 P=np.array(fit['XYZ'])
 for i in fit['trainingRows']:
  C=np.array(cams[i]['C']);d=P-C;length=np.linalg.norm(d);d/=length
  # Source coordinates use Y-up; Blender uses x,z,-y ordering (see existing render conversion).
  origin=Vector((C[0],-C[2],C[1]));direction=Vector((d[0],-d[2],d[1]));hit,loc,no,face,ob,mat=scene.ray_cast(dg,origin,direction,distance=length+200)
  if hit:x.append({'landmark':name,'row':i,'object':ob.name,'hitXYZ':list(loc),'hitDistance':(loc-origin).length,'landmarkDistance':length,'differenceM':(loc-origin).length-length})
  else:x.append({'landmark':name,'row':i,'object':None,'landmarkDistance':length})
print(json.dumps(x,indent=2));(O/'historic-ray-audit-public.json').write_text(json.dumps(x,indent=2))
