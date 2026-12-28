"""Audit mapped source-corroborated tree row candidate ground and existing
physical tree asset dimensions before any scenic instances are added."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=json.load(open(R/'northern-mapped-tree-row-relaxed-candidates-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();assets=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render:continue
 n=o.name.lower()
 if 'tree' not in n and 'foliage' not in n and 'canopy' not in n:continue
 box=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lo,hi=box.min(0),box.max(0)
 assets.append(dict(name=o.name,bounds=[lo.tolist(),hi.tolist()],faces=len(o.data.polygons),materials=[m.name for m in o.data.materials if m],collections=[c.name for c in o.users_collection]))
out=[]
for q in Q:
 if q['medianReserveGreen'] is None or q['medianReserveGreen']<.45:continue
 x,y=q['worldXY'];loc=Vector((x,y,30));g=None
 for _ in range(50):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=50)
  if not ok:break
  if n.z>.55 and any(k in o.name.lower()for k in ('mapped terrain','public bank','public northern','raised bank','bank ribbon','upper promenade','promenade paving','continuous graded')):
   g=l;name=o.name;break
  if n.z>.55 and ('city proxy' in o.name.lower() or 'building' in o.name.lower()):break
  loc=l+Vector((0,0,-.025))
 if g is None:continue
 # Exclude if an existing tree canopy already occupies the target footprint.
 collision=[]
 for a in assets:
  lo,hi=np.asarray(a['bounds']);margin=3
  if lo[0]-margin<x<hi[0]+margin and lo[1]-margin<y<hi[1]+margin:collision.append(a['name'])
 if collision:continue
 out.append(dict(**q,ground=list(g),groundObject=name))
(R/'northern-mapped-tree-actual-support-private.json').write_text(json.dumps(dict(assets=assets,accepted=out),indent=2));print('existing source tree parts',len(assets),'ground-confirmed candidate trees',len(out),flush=True)
for a in assets:
 if 'irregular tree B' in a['name'] or 'irregular tree A' in a['name']:print(a['name'],np.round(a['bounds'],2).tolist(),a['faces'],a['collections'],flush=True)
