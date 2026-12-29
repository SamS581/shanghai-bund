"""Optional farther static visitors constrained by anonymous training density
and the existing physical promenade ground. No exact source individuals,
unwalked area survey or real pedestrian trajectories."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-future-visitor-layout-private.json'));s=bpy.context.scene;proto={};existing=[]
 for o in s.objects:
  if o.instance_type!='COLLECTION' or not o.instance_collection or 'visitor' not in o.name.lower():continue
  c=o.instance_collection
  if not any(x.type=='MESH' for x in c.all_objects):continue
  if not all(.02<abs(k)<10 for k in o.scale):continue
  if 'hsrd' not in (o.name+' '+c.name).lower() and not any('hsrd' in x.name.lower() for x in c.all_objects):continue
  proto.setdefault(c.name,o)
  if not o.hide_render:existing.append(np.array(o.matrix_world.translation)[:2])
 if len(proto)<3:return dict(placed=0,reason='No reusable authorized visitor prototypes')
 pool=list(proto.values());group=bpy.data.collections.new('2004 optional future anonymous visitors');s.collection.children.link(group);bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();used={};skipped=0
 for j,q in enumerate(D['placements']):
  p=Vector(q['world'])
  if any(np.linalg.norm(np.array(p)[:2]-v)<.80 for v in existing):skipped+=1;continue
  hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2)
  if not hit or n.z<.7 or abs(l.z-p.z)>.55 or not any(k in o.name.lower() for k in ('promenade','paving','deck','plaza')) or any(k in o.name.lower() for k in ('roof','wall','rail','water','canopy')):skipped+=1;continue
  ob=pool[q['prototypeIndex']%len(pool)].copy();ob.animation_data_clear();ob.parent=None;ob.name=f'2004 future anonymous visitor {j:03d}';ob.hide_render=False;ob.hide_viewport=False;ob.location=l;ob.rotation_euler.z+=q['yaw'];ob.scale*=q['scale'];group.objects.link(ob);ob.hide_set(False);used[ob.name]=float(l.z)
 bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
 def feet():
  low={};high={}
  for ins in dep.object_instances:
   if not ins.parent or ins.object.type!='MESH' or ins.parent.name not in used:continue
   name=ins.parent.name;bb=[(ins.matrix_world@Vector(v)).z for v in ins.object.bound_box];low[name]=min(low.get(name,1e8),min(bb));high[name]=max(high.get(name,-1e8),max(bb))
  return low,high
 low,high=feet();removed=0
 for name,z in list(used.items()):
  o=bpy.data.objects[name]
  if name not in low or not 1.05<high[name]-low[name]<2.15:bpy.data.objects.remove(o,do_unlink=True);del used[name];removed+=1;continue
  o.location.z+=z-low[name]
 bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();low,high=feet();err=[abs(low[k]-z)for k,z in used.items()];assert len(err)==len(used) and max(err,default=0)<.05
 return dict(candidate=len(D['placements']),groundedOptionalVisitors=len(used),rejectedGroundOrExistingOverlap=skipped,rejectedPrototypeHeight=removed,maxFootResidualM=max(err,default=0),prototypeCount=len(pool),limits='Fictional static contextual crowd based on coarse training labels, no source identities, precise locations, or additional walkable-route claim.')
