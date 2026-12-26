import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-stair-coherent-1703';d=json.load(open(O/'stair-fit-1703-public.json'));t=d['topWarningStripe'];g=d['connectedGuardFit'];L=d['lowerNosings'];P=np.array(t['farObservedXYZ']);Q=np.array(t['nearObservedXYZ']);axis=np.array(g['axis']);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();rows=[]
def B(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
for a in [-1.45,-1.1,-.8,-.5,-.15,.15,1,2,4,5.8]:
 for b in [.1,.5,.9]:
  p=P*(1-b)+Q*b+a*axis;p[1]=2.
  hit,co,norm,i,o,_=s.ray_cast(dg,B(p),Vector((0,0,-1)),distance=10)
  rows.append({'station':a,'inwardFraction':b,'hit':o.name if hit else None,'Y':float(co.z)if hit else None,'material':o.data.materials[o.data.polygons[i].material_index].name if hit and o.type=='MESH'and i<len(o.data.polygons) and len(o.data.materials)>0 else None})
print(json.dumps(rows,indent=2));(O/'stair-old-ground-audit-public.json').write_text(json.dumps(rows,indent=2))
print('MATERIALS',[(m.name,m.users)for m in bpy.data.materials if any(k in m.name.lower()for k in ['granite','paving','slab','pavement','railing','steel'])])
