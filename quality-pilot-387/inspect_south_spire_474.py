import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';f=json.load(open(p/'south-spire-474-fit.json'));x,y,z=f['spireTop']['worldM'];rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith(('solid east context','solid building ','solid south context','solid north context')):continue
 v=np.asarray([o.matrix_world@Vector(a) for a in o.bound_box]);a=v.min(0);b=v.max(0);dist=max(a[0]-x,0,x-b[0])**2+max(a[1]+z,0,-z-b[1])**2;rows.append({'object':o.name,'id':o.pass_index,'distanceM':dist**.5,'boundsMinXYZ':a.tolist(),'boundsMaxXYZ':b.tolist(),'heightM':float(b[2]-a[2])})
rows.sort(key=lambda q:q['distanceM']);(p/'south-spire-474-nearby.json').write_text(json.dumps(rows[:12],indent=2));print(rows[:6],flush=True)
