"""Locate visible model geometry responsible for the unnatural façade overhang in actual eye render."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-urban-eye-audit-1825';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;dg=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update()
def xyz(v):return [v[0],v[2],-v[1]]
print('CAM',xyz(c.location),c.data.lens,s.render.resolution_x,s.render.resolution_y)
W,H=960,600;f=c.data.lens/36*W
samples=[];names=set()
for y in [20,55,90,120,145,155,165,175,190,205,220,240,270,300,325]:
 for x in [160,200,235,280,320,355,375,393,405,413,425,438,451]:
  v=Vector(((x-(W-1)/2)/f,-(y-(H-1)/2)/f,-1));direction=c.matrix_world.to_quaternion()@v.normalized()
  ok,loc,n,ix,ob,mat=s.ray_cast(dg,c.matrix_world.translation,direction,distance=1000)
  if ok:names.add(ob.name);samples.append({'px':[x,y],'object':ob.name,'face':ix,'hitXYZ':xyz(loc),'cameraDist':(loc-c.location).length})
objects=[]
for name in sorted(names):
 o=bpy.data.objects.get(name);v=np.array([xyz(o.matrix_world@Vector(x))for x in o.bound_box]);objects.append({'name':name,'boundsXYZ':[v.min(0).tolist(),v.max(0).tolist()],'faces':len(o.data.polygons)if o.type=='MESH'else None,'materials':[m.name for m in o.data.materials if m]if o.type=='MESH'else []})
rep={'eyeCameraXYZ':xyz(c.location),'samples':samples,'hitObjects':objects}
(O/'eye-ray-hits-public.json').write_text(json.dumps(rep,indent=2))
from collections import Counter
print(Counter(x['object']for x in samples));print(json.dumps(objects,indent=2))
