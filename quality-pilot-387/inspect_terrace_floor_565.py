import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
out=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 v=np.array([list(o.matrix_world@Vector(b)) for b in o.bound_box])
 lo=v.min(0);hi=v.max(0)
 if hi[1]<55 or lo[1]>94 or hi[0]<6 or lo[0]>14 or hi[2]<-5.3 or lo[2]>-.5:continue
 if o.name.startswith(('leaning steel post','steel tension wire','crowd','HSRD','scanned visitor')):continue
 out.append({'name':o.name,'min':lo.tolist(),'max':hi.tolist(),'vertices':len(o.data.vertices),'mat':[m.name if m else None for m in o.data.materials]})
Path('quality-pilot-387/terrace-565-floor-inventory-private.json').write_text(json.dumps(out,indent=2));print(len(out))
