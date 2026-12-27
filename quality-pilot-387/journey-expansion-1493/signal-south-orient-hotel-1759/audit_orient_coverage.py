import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-orient-hotel-1759';P=np.array(json.load(open(D/'orient-context-public.json'))['actual_polygon_xz'])
def inside(q):
 x,z=q;n=False
 for a,b in zip(P,np.roll(P,-1,axis=0)):
  if (a[1]>z)!=(b[1]>z) and x<(b[0]-a[0])*(z-a[1])/(b[1]-a[1])+a[0]:n=not n
 return n
scene=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();samples=[]
for x in np.linspace(P[:,0].min()+1,P[:,0].max()-1,10):
 for z in np.linspace(P[:,1].min()+1,P[:,1].max()-1,10):
  if inside((x,z)):
   hit,loc,normal,index,ob,m=scene.ray_cast(deps,Vector((float(x),-float(z),120.)),Vector((0,0,-1)),distance=140.)
   samples.append({'xz':[float(x),float(z)],'hit':ob.name if hit else None,'y':float(loc.z)if hit else None,'face':int(index)if hit else None})
(O:=D/'orient-coverage-audit-private.json').write_text(json.dumps(samples,indent=2))
from collections import Counter
print(Counter((q['hit'],round(q['y'],1)if q['y'] is not None else None)for q in samples))
