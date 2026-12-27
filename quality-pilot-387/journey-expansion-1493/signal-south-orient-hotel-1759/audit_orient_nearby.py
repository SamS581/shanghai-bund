"""Read-only exact context audit: nearby components, not deletion."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-orient-hotel-1759';P=np.array(json.load(open(D/'orient-context-public.json'))['actual_polygon_xz']);lo=P.min(0)-5;hi=P.max(0)+5
scene=bpy.context.scene;out=[]
for o in scene.objects:
 if o.type!='MESH' or o.hide_render:continue
 co=np.array([tuple(o.matrix_world@Vector(x))for x in o.bound_box])[:,[0,2,1]];co[:,2]*=-1;xx=co[:,[0,2]]
 if not np.all(xx.max(0)>=lo) or not np.all(xx.min(0)<=hi) or co[:,1].max()<8:continue
 if len(o.data.vertices)>1500000:continue
 v=np.array([tuple(o.matrix_world@x.co)for x in o.data.vertices])[:,[0,2,1]];v[:,2]*=-1
 xz=v[:,[0,2]];ix=np.all((xz>=lo)&(xz<=hi),axis=1)&(v[:,1]>=8)
 if ix.any():out.append({'name':o.name,'containedVertices':int(ix.sum()),'localMinXYZ':v[ix].min(0).tolist(),'localMaxXYZ':v[ix].max(0).tolist(),'totalVertices':len(v)})
print(json.dumps(out,indent=2));(D/'orient-nearby-audit-private.json').write_text(json.dumps(out,indent=2))
