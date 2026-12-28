"""Append exact independently verified sign and optional road marking geometry
to the same physical shoreline scenes. Revalidate support; no new routing."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-2];road_enabled=sys.argv[-1]=='road';assert mode in ('day','dusk','night')
s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def get(path,n):
 assert n not in bpy.data.objects
 with bpy.data.libraries.load(str(R/path),link=False)as(src,dst):
  assert n in src.objects;dst.objects=[n]
 return dst.objects[0]
sign=get('signal-dusk-landward-sign-grounded-2004-trial.blend','2004 source-measured grounded wayfinding sign')
Q=np.load(R/'northern-lawn-sign-plane-private.npz');G=np.load(R/'northern-lawn-landward-support-private.npz');top=Q['top'];right=Q['right'];w=float(Q['width']);h=float(G['height']);support=[]
for delta in (-w*.35,0,w*.35):
 x,y,z=top+right*delta;loc=Vector((x,-z,h+1))
 for _ in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=8)
  if not hit:break
  if o.type=='MESH'and n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','lawn'))and h-1.1<l.z<h+.2:support.append(float(l.z));break
  loc=l+Vector((0,0,-.025))
assert len(support)==3 and np.ptp(support)<.08
s.collection.objects.link(sign);rep={'mode':mode,'signRootSupports':len(support),'signRootHeightRangeM':float(np.ptp(support)),'roadEnabled':road_enabled}
if road_enabled:
 paint=get('signal-dusk-northern-road-markings-2004-trial.blend','2004 corroborated three partial roadway marking strips')
 # Current road-only ground ray test, unaffected by scenic vehicles.
 def kind(n):
  if 'physically worn white road marking' in n:return 3
  if 'mapped carriageway micro-asphalt' in n:return 2
  if any(a in n for a in ('inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid','1992 lower plaza inferred physical extension','1992 worn curb stone','upper deck granite')):return 1
  return 0
 V=[];F=[];tags=[]
 for ob in s.objects:
  if ob.type!='MESH'or ob.hide_render:continue
  kk=[kind(m.name if m else '')for m in ob.data.materials]
  if not any(kk):continue
  m=ob.evaluated_get(deps).data;m.calc_loop_triangles();off=len(V);V.extend([ob.matrix_world@v.co for v in m.vertices])
  for tr in m.loop_triangles:
   k=kk[tr.material_index] if tr.material_index<len(kk)else 0
   if k:F.append(tuple(off+j for j in tr.vertices));tags.append(k)
 tree=BVHTree.FromPolygons(V,F,all_triangles=True);tags=np.array(tags);d=[]
 for p in paint.data.polygons:
  c=paint.matrix_world@p.center;origin=Vector((c.x,c.y,c.z+.4));l,n,i,dist=tree.ray_cast(origin,Vector((0,0,-1)),2)
  assert l is not None and n.z>.75 and tags[i]==2 and abs(c.z-l.z)<.045,(p.index,c.z,l.z if l else None,tags[i]if i is not None else None)
  d.append(float(c.z-l.z))
 match=[m for m in bpy.data.materials if 'physically worn white road marking' in m.name and m!=paint.data.materials[0]]
 if match:paint.data.materials[0]=match[0]
 s.collection.objects.link(paint);rep.update({'roadSupportSamples':len(d),'maximumPaintOffsetM':max(d),'minimumPaintOffsetM':min(d)})
(R/f'northern-sign-road-{mode}-support-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-sign-road-2004-trial.blend'),compress=False)
