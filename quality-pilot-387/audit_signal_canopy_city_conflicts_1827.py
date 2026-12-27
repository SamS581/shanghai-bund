import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-urban-eye-audit-1825';O.mkdir(exist_ok=True)
bpy.context.view_layer.update()
def arr(o):return np.asarray([tuple(o.matrix_world@v.co)for v in o.data.vertices])[:,[0,2,1]]*[1,1,-1]
objects=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 if any(x in o.name.lower()for x in ['1683','guangming','1788','1791 connected crown','1651 bright']):
  V=arr(o);n=len(V);b=[V.min(0).tolist(),V.max(0).tolist()] if n else None
  if not b:continue
  objects.append({'name':o.name,'V':n,'F':len(o.data.polygons),'boundsXYZ':b})
  if o.name in ['1772 Guangming physical visible podium relief','1788 measured bevelled physical shaft','1791 connected crown and podium cap','1683 observed mature roadside canopy hull foliage','1651 Bright source-consistent physical crown']:
   if o.name.startswith('1683'):V=V.reshape(-1,3)
   np.savez_compressed(O/(o.name.split()[0]+'-'+o.name.split()[1]+'-geometry-private.npz'),V=V)
(O/'canopy-city-geometry-public.json').write_text(json.dumps(objects,indent=2));print(json.dumps(objects,indent=2))
