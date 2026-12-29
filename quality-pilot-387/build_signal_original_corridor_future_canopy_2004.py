"""Extend visible landward canopy in the unfinished route context from
actual corroborated source crown clusters. Reuse the previously verified
Poly Haven CC0 broadleaf asset as an approximate shape proxy; this is distant
scenery, not a finished or certified walk extension."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';A=Path.cwd()/'restore/tree-source'
def build(widen=1.12):
 D=json.load(open(R/'original-corridor-future-canopy-layout-private.json'));M=json.load(open(A/'jacaranda_proxy_reduced-metrics.json'));assert M['license']=='CC0';s=bpy.context.scene
 col=bpy.data.collections.get('2004 CC0 reusable broadleaf proxy')
 if col is None:
  with bpy.data.libraries.load(str(A/'jacaranda_proxy_reduced.blend'),link=False)as(src,dst):dst.objects=[n for n in src.objects if n.startswith('CC0 Poly Haven Jacaranda source proxy reduced')]
  assert len(dst.objects)==1 and dst.objects[0];col=bpy.data.collections.new('2004 CC0 reusable broadleaf proxy');col.objects.link(dst.objects[0])
 bounds=np.array(M['bounds']);span=bounds[1]-bounds[0];bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();out=[];skip=0
 for i,d in enumerate(D['placements']):
  x,y=d['baseXY'];p=Vector((x,y,d['bottomSourceZ']-.20));g=None
  for j in range(25):
   ok,l,n,ix,o,m=s.ray_cast(dep,p,Vector((0,0,-1)),distance=17.)
   if not ok:break
   name=o.name.lower()
   if n.z>.65 and not any(k in name for k in ('leaf','foliage','canopy','visitor','wall','building','roof','tree','kiosk','rail','water')) and any(k in name for k in ('ground','terrain','paving','plaza','grass','sidewalk','road','street')):
    g=float(l.z);break
   p=l+Vector((0,0,-.025))
  if g is None or not 3.8<d['topZ']-g<16.:skip+=1;continue
  w,depth=np.array(d['crownExtentM'])*widen;sx=float(np.clip(w/span[0],.13,.68));sy=float(np.clip(depth/span[1],.13,.68));sz=float(np.clip((d['topZ']-g)/span[2],.18,.78))
  e=bpy.data.objects.new(f'2004 future source constrained broadleaf scenery {i}',None);s.collection.objects.link(e);e.instance_type='COLLECTION';e.instance_collection=col;e.rotation_euler.z=d['yaw'];e.scale=(sx,sy,sz);e.location=(x,y,g-bounds[0,2]*sz);out.append(dict(station=d['station'],sourceCells=d['sourceCells'],heightM=d['topZ']-g))
 bpy.context.view_layer.update();return dict(supportedClusterCount=len(D['placements']),groundedProxyInstances=len(out),rejectedGround=skip,sourceCells=sum(q['sourceCells']for q in out),stationRange=[min(q['station']for q in out),max(q['station']for q in out)] if out else None,uniqueProxyPolygons=M['reducedPolygons'],limits='Future landward context only, approximate tree crowns; no new walkable route or exact individual tree scan.')
