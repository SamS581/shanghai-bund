"""Identify nearby licensed anonymous visitor meshes actually projected into
the same grounded sign walking camera. No changes to source assets."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');G=np.load(R/'northern-lawn-sign-plane-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
top=G['top'];base=Q['C'][54][[0,2]];v=top[[0,2]]-base;v/=np.linalg.norm(v);p=base+1.7*v;loc=Vector((p[0],-p[1],1.5));ground=None
for _ in range(30):
 hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):ground=l;break
 loc=l+Vector((0,0,-.025))
assert ground is not None
cam=s.camera;cam.location=ground+Vector((0,0,1.65));target=Vector((top[0],-top[2],top[1]-1.2));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();rows=[]
for ins in deps.object_instances:
 o=ins.object
 if o.type!='MESH' or 'visitor'not in o.name.lower():continue
 corners=[ins.matrix_world@Vector(v)for v in o.bound_box];co=np.array([list(world_to_camera_view(s,cam,p))for p in corners]);lo,hi=co.min(0),co.max(0);x0,y0=np.maximum(lo[:2],0);x1,y1=np.minimum(hi[:2],1)
 if lo[2]<=.1 or x1<=x0 or y1<=y0:continue
 center=sum(corners,Vector((0,0,0)))/8;distance=(center-cam.location).length
 if distance>12:continue
 area=float((x1-x0)*(y1-y0)*650*488);row={'object':o.name,'mesh':o.data.name,'distanceM':distance,'projectedVisibleBoundsPixels':area,'boundsNormalized':[float(x0),float(y0),float(x1),float(y1)],'faceCount':len(o.data.polygons),'sourceMeshUsers':o.data.users,'instance':bool(ins.is_instance)}
 if len(o.data.materials)==1:
  mat=o.data.materials[0];ns=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE'and n.image]if mat and mat.use_nodes else[];row['imageNodes']=[{'name':n.name,'img':n.image.name,'size':list(n.image.size),'vectorLinks':[l.from_node.type for l in n.inputs['Vector'].links]}for n in ns]
 rows.append(row)
rows.sort(key=lambda r:-r['projectedVisibleBoundsPixels']);(R/'visible-visitor-walk-detail-private.json').write_text(json.dumps(rows,indent=2))
print([(r['object'],round(r['distanceM'],2),round(r['projectedVisibleBoundsPixels']),r['boundsNormalized'])for r in rows[:10]],flush=True)
