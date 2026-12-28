"""Read-only measured physical scene audit of walking eye height and visitor
foot placement against the actually rendered stone deck. Does not move assets."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];s=bpy.context.scene;s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();W=lambda q: Vector((q[0],-q[2],q[1]));target='1792 connected graded photographic-pattern stone deck'
def heights(xy,z):
 pos=Vector((xy[0],xy[1],z+3));hidden=None;visible=None
 for _ in range(60):
  hit,p,n,idx,o,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=15)
  if not hit:break
  if n.z>.55:
   if o.name==target and visible is None:visible=float(p.z)
   if any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')) and hidden is None:hidden=float(p.z)
  if hidden is not None and visible is not None:break
  pos=p+Vector((0,0,-.015))
 return hidden,visible
eyes=[]
for i in range(44,89):
 p=W(C[i]);t=W(C[min(i+1,88)])-W(C[max(i-1,44)]);t.z=0
 if t.length<.05:continue
 t.normalize();lat=Vector((-t.y,t.x,0))
 for offset in (-.6,0,.6):
  q=p+lat*offset;old,new=heights(q,q.z)
  if old is not None and new is not None:
   a=Vector((q.x,q.y,new+1.65));clear=all(not s.ray_cast(deps,a,d,distance=.30)[0]for d in (t,-t,lat,-lat));eyes.append(dict(row=i,offset=offset,hidden=old,visible=new,relativeOldEye=old+1.65-new,proposedClear=clear))
feet={}
for inst in deps.object_instances:
 if not inst.parent or inst.object.type!='MESH':continue
 o=inst.parent;name=o.name
 if not name.startswith('2004 southern visible background visitor'):continue
 z=min((inst.matrix_world@Vector(v)).z for v in inst.object.bound_box);feet[name]=min(feet.get(name,1e9),float(z))
rows=[]
for n,z in feet.items():
 o=bpy.data.objects[n];xy=o.location;old,new=heights(xy,z)
 if old is not None and new is not None:rows.append(dict(name=n,footZ=z,hidden=old,visible=new,visualLift=new-z,animation=bool(o.animation_data and o.animation_data.action)))
out=dict(eyes=eyes,feet=rows);(R/'visible-deck-eye-feet-audit-private.json').write_text(json.dumps(out,indent=2))
def stats(a):return dict(count=len(a),minimum=float(np.min(a)),median=float(np.median(a)),maximum=float(np.max(a)))
print('visible deck eye relative existing',stats([q['relativeOldEye'] for q in eyes]),'proposed clearance',sum(q['proposedClear'] for q in eyes),'of',len(eyes),flush=True)
print('static southern visitor foot discrepancies',stats([q['visualLift']for q in rows]),'above 8cm',sum(abs(q['visualLift'])>.08 for q in rows),flush=True)
