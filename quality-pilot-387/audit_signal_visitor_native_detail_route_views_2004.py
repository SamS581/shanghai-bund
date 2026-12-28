"""Read-only multi-view audit for existing anonymous licensed visitor
prototypes visible at several physically supported walking eye positions.
Prioritize native material detail, not identity or new people."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A=Q['C'],Q['A'];s=bpy.context.scene;cam=s.camera;res=[];views=[]
def W(v):return Vector((v[0],-v[2],v[1]))
for i in (52,54,56,58,60):
 deps=bpy.context.evaluated_depsgraph_get();xy=C[i][[0,2]];loc=Vector((xy[0],-xy[1],C[i,1]+1.5));ground=None
 for _ in range(35):
  hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
  if not hit:break
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):ground=l;break
  loc=l+Vector((0,0,-.025))
 if ground is None:continue
 direction=W(A[2]);direction.z=-.06;direction.normalize();cam.location=ground+Vector((0,0,1.65));cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 views.append({'sourceIndex':i,'groundEyeHeightM':1.65})
 for ins in deps.object_instances:
  o=ins.object
  if o.type!='MESH' or 'visitor' not in o.name.lower():continue
  corners=[ins.matrix_world@Vector(v)for v in o.bound_box];co=np.array([list(world_to_camera_view(s,cam,p))for p in corners]);lo,hi=co.min(0),co.max(0);x0,y0=np.maximum(lo[:2],0);x1,y1=np.minimum(hi[:2],1)
  if lo[2]<=.1 or x1<=x0 or y1<=y0:continue
  center=sum(corners,Vector((0,0,0)))/8;distance=(center-cam.location).length;area=float((x1-x0)*(y1-y0)*650*488)
  if distance>9 or area<2500:continue
  bb=np.array([list(v)for v in corners]);visible=0
  for f in (.40,.65,.85):
   p=Vector((center.x,center.y,float(bb[:,2].min()+f*np.ptp(bb[:,2]))));ray=p-cam.location;hit,l,n,ix,ob,ma=s.ray_cast(deps,cam.location,ray.normalized(),distance=ray.length+.08)
   if hit and ob.name==o.name:visible+=1
  if visible<1:continue
  if len(o.data.materials)!=1:continue
  m=o.data.materials[0];ns=[n for n in m.node_tree.nodes if n.type=='TEX_IMAGE'and n.image]if m and m.use_nodes else[]
  if len(ns)!=1 or max(ns[0].image.size)<1024:continue
  res.append({'sourceIndex':i,'object':o.name,'distanceM':distance,'areaPixels':area,'boundsNormalized':[float(x0),float(y0),float(x1),float(y1)],'visibleTorsoHeadProbes':visible,'nativeTextureSize':list(ns[0].image.size),'faces':len(o.data.polygons)})
res.sort(key=lambda x:-x['areaPixels']);(R/'visitor-native-detail-route-views-private.json').write_text(json.dumps({'views':views,'visibleAssets':res},indent=2));print('views',len(views),'visible',len(res),[(x['sourceIndex'],x['object'],round(x['areaPixels']))for x in res[:18]],flush=True)
