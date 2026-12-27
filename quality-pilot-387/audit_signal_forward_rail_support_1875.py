import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';s=bpy.context.scene;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];terr=bpy.data.objects['1656 continuous graded mapped terrain'];P=json.load(open(J/'signal-forward-rail-fit-1874/forward-rail-fit-public.json'))['pointsXYZ']
def hit(ob,x,z):
 inv=ob.matrix_world.inverted();ok,p,n,i=ob.ray_cast(inv@Vector((x,-z,9)),inv.to_3x3()@Vector((0,0,-1)),distance=30.);return round(float((ob.matrix_world@p).z),3)if ok else None
for k,p in P.items():
 x,y,z=p; t=np.array([.65,.76]);n=np.array([.76,-.65]);print(k,[(d,hit(deck,x-n[0]*d,z-n[1]*d),hit(terr,x-n[0]*d,z-n[1]*d))for d in [0,.25,.5,1,2,3,4,5,6,8,10,12]])
for o in s.objects:
 if o.type!='MESH' or o.hide_render or not any(t in o.name.lower()for t in ('guard','fence','parapet','balustrade','rail','pier')):continue
 v=np.array([[q.x,q.z,-q.y]for p in o.bound_box for q in [o.matrix_world@Vector(p)]]);lo=v.min(0);hi=v.max(0)
 if lo[0]<400 and hi[0]>225 and lo[2]<760 and hi[2]>550:print(o.name,len(o.data.polygons),lo,hi)
