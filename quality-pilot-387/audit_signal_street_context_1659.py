"""Quick actual-camera visibility diagnostic targeting missing street context.
Only reads the compact scene; no material or geometry changes."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-street-context-audit-1659';O.mkdir(exist_ok=True);s=bpy.context.scene;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cam=s.camera
def world(q):return Vector((q[0],-q[2],q[1]))
cases={'source65':(65,[191.,-5.5,546.8],850),'source62':(62,[191.5,-4.1,518.],720)}
out={}
for name,(i,t,F)in cases.items():
 c=C[i];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();R=[]
 for y in range(110,400,20):
  for x in range(20,1060,40):
   dd=cam.matrix_world.to_3x3()@Vector(((x-539.5)/F,(359.5-y)/F,-1));h,pt,n,fi,b,_=s.ray_cast(dg,cam.location,dd.normalized(),distance=2500)
   row={'pixel':[x,y],'firstHit':b.name if h else None,'hitXYZ':[pt.x,pt.z,-pt.y]if h else None}
   if h and b.type=='MESH' and fi>=0 and fi<len(b.data.polygons):row['material']=b.data.materials[b.data.polygons[fi].material_index].name
   R.append(row)
 out[name]=R
(O/'actual-street-rays-private.json').write_text(json.dumps(out,indent=2))
from collections import Counter
rep={k:{'sampleCount':len(v),'objectHits':dict(Counter(x['firstHit']or'no-hit'for x in v)),'materialHits':dict(Counter(x.get('material','no-hit')for x in v))}for k,v in out.items()};(O/'actual-street-rays-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
