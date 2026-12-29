"""Optional fictional anonymous regional population. Restage only existing
rights-cleared project visitor prototypes; no copying or identifying people
from source images. Coarse training-only density, independently generated
locations, physical deck alignment, central clear path."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(extended=False,natural=False):
 D=json.load(open(R/('original-corridor-third-synthetic-visitor-natural-layout-private.json' if natural else ('original-corridor-third-synthetic-visitor-extended-layout-private.json' if extended else 'original-corridor-third-synthetic-visitor-layout-private.json'))));s=bpy.context.scene;proto={}
 for o in s.objects:
  if o.instance_type!='COLLECTION' or not o.instance_collection or 'visitor' not in o.name.lower():continue
  c=o.instance_collection
  if not any(x.type=='MESH' for x in c.all_objects):continue
  if not all(.02<abs(k)<10 for k in o.scale):continue
  # Existing project HSRD or equivalent source-audited prototype only.
  if 'hsrd' not in (o.name+' '+c.name).lower() and not any('hsrd' in x.name.lower() for x in c.all_objects):continue
  proto.setdefault(c.name,o)
 if len(proto)<3:raise RuntimeError('Insufficient existing project-authorized HSRD visitor prototypes')
 prototypes=list(proto.values());detailPool=sorted(prototypes,key=lambda ob:sum(len(x.data.polygons) for x in ob.instance_collection.all_objects if x.type=='MESH'),reverse=True)[:max(5,min(18,len(prototypes)//4))];detailedSet=set();group=bpy.data.collections.new('2004 third regional optional anonymous visitors');s.collection.children.link(group);created={}
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 for j,p in enumerate(D['placements']):
  pt=Vector(p['world'])
  if natural and (R/'original-corridor-third-vendor-fit-private.json').exists():
   vb=np.array(json.load(open(R/'original-corridor-third-vendor-fit-private.json'))['apexWorld'])
   if np.linalg.norm(np.array(pt)[:2]-vb[:2])<1.65:continue
  hit,l,n,idx,obj,M=s.ray_cast(deps,pt+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2)
  if not hit or obj.name not in ('2004 third corridor corridor refined upper promenade paving','2004 third corridor regional landward extension paving') or abs(l.z-pt.z)>.07:continue
  # Reuse the already-authorized high-detail instances close to the center
  # walking strip; never load new per-visitor geometry. This is a fixed
  # spatial choice, not a camera-dependent change in identity.
  near=natural and not p.get('onLandwardExtension',False) and .20<p['fraction']<.80
  pool=detailPool if near else prototypes
  ob=pool[p['prototypeIndex']%len(pool)].copy();ob.animation_data_clear();ob.parent=None;ob.name='2004 third anonymous visitor %03d'%j;ob.hide_render=False;ob.hide_viewport=False;ob.location=l;ob.rotation_euler.z+=p['yaw'];ob.scale*=p['scale'];group.objects.link(ob);ob.hide_set(False);created[ob.name]=float(l.z)
  if near:detailedSet.add(ob.name)
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 def feet():
  low={};high={}
  for ins in deps.object_instances:
   if not ins.parent or ins.object.type!='MESH' or ins.parent.name not in created:continue
   name=ins.parent.name;bb=[(ins.matrix_world@Vector(v)).z for v in ins.object.bound_box]
   low[name]=min(low.get(name,1e8),min(bb));high[name]=max(high.get(name,-1e8),max(bb))
  return low,high
 low,high=feet();removed=[]
 for name,ground in list(created.items()):
  o=bpy.data.objects[name]
  if name not in low or not 1.05<high[name]-low[name]<2.15:
   bpy.data.objects.remove(o,do_unlink=True);removed.append(name);del created[name];continue
  o.location.z+=ground-low[name]
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();low,high=feet();assert len(low)==len(created) and len(low)>35
 residual=[abs(low[name]-z)for name,z in created.items()];assert max(residual)<.04
 return dict(anonymousVisitors=len(created),prototypeCount=len(prototypes),nearDetailedPrototypeInstances=len(detailedSet&set(created)),detailPoolCount=len(detailPool),rejectedWrongHeightOrMissingFeet=len(removed),maxFootToGroundM=max(residual),layoutMinimumSpacingM=D['minimumSpacingM'],sourceDerived='coarse population count only',naturalTrial=natural,limits='Reused existing project HSRD assets, synthetic poses/placements, static optional crowd, no actual person identities or exact locations.')
