"""Align only audited static anonymous visitor feet to the physically visible
stone deck. Preserve xy placement, horizontal clearance and all animations."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'visible-deck-eye-feet-audit-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();target='1792 connected graded photographic-pattern stone deck';names={q['name']:q for q in D['feet']};before={}
 for inst in deps.object_instances:
  if not inst.parent or inst.object.type!='MESH' or inst.parent.name not in names:continue
  name=inst.parent.name;z=min((inst.matrix_world@Vector(v)).z for v in inst.object.bound_box);before[name]=min(before.get(name,1e9),float(z))
 assert len(before)==len(names)
 edits={}
 for name,oldZ in before.items():
  q=names[name];o=bpy.data.objects[name];assert not(q['animation'] or (o.animation_data and o.animation_data.action));assert abs(oldZ-q['footZ'])<.05
  if abs(q['visualLift'])<=.045 or abs(q['visualLift'])>.75:continue
  pos=Vector((o.location.x,o.location.y,oldZ+3));new=None
  for _ in range(60):
   ok,p,n,i,ob,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=15)
   if not ok:break
   if ob.name==target and n.z>.55:new=float(p.z);break
   pos=p+Vector((0,0,-.015))
  assert new is not None and abs(new-q['visible'])<.035
  o.location.z+=new-oldZ;edits[name]=new
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();after={}
 for inst in deps.object_instances:
  if not inst.parent or inst.object.type!='MESH' or inst.parent.name not in edits:continue
  n=inst.parent.name;z=min((inst.matrix_world@Vector(v)).z for v in inst.object.bound_box);after[n]=min(after.get(n,1e9),float(z))
 assert set(after)==set(edits);res=[abs(after[k]-edits[k])for k in after];assert max(res,default=0)<.025
 return dict(groundedStaticVisitors=len(after),maxGroundResidualM=max(res,default=0),xyUnchanged=True,geometryUnchanged=True,limits='Internal visible scene ground correction for existing anonymous static visitors; no claim of actual observed identity.')
