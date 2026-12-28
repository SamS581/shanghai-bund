"""Matched closer 1.65 m eye-height walking inspection of one existing
anonymous licensed visitor, actual physical path support and camera clearance."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');G=np.load(R/'northern-lawn-sign-plane-private.npz');D=json.loads((R/'visitor-native-detail-selection-private.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def findground(x,y,z):
 loc=Vector((x,y,z+1.8))
 for _ in range(30):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
  if not hit:break
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):return l
  loc=l+Vector((0,0,-.025))
 return None
top=G['top'];base=Q['C'][54][[0,2]];v=top[[0,2]]-base;v/=np.linalg.norm(v);p=base+1.7*v;ground=findground(p[0],-p[1],1.5);assert ground is not None
cam=s.camera;cam.location=ground+Vector((0,0,1.65));target0=Vector((top[0],-top[2],top[1]-1.2));cam.rotation_euler=(target0-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();prior=cam.location.copy();candidates=[]
for ins in deps.object_instances:
 if ins.object.name!=D['object']or ins.object.type!='MESH':continue
 cs=[ins.matrix_world@Vector(q)for q in ins.object.bound_box];bb=np.array([list(x)for x in cs]);c=sum(cs,Vector((0,0,0)))/8;uv=world_to_camera_view(s,cam,c);dist=(c-prior).length
 if uv.z>0 and .38<uv.x<.77 and .0<uv.y<.8:candidates.append((abs(dist-D['distanceM']),c,bb))
assert candidates;_,c,bb=min(candidates,key=lambda x:x[0]);away=prior-c;away.z=0;away.normalize();target=Vector((c.x,c.y,float(bb[:,2].min()+.73*np.ptp(bb[:,2]))));selected=None
for dist in (1.55,1.7,1.9,2.1,2.3,2.6):
 loc=c+away*dist;g=findground(loc.x,loc.y,prior.z)
 if g is None:continue
 pos=g+Vector((0,0,1.65));ray=target-pos;hit,l,n,ix,o,ma=s.ray_cast(deps,pos,ray.normalized(),distance=ray.length+.10)
 if hit and o.name==D['object']:selected=(pos,dist);break
assert selected is not None
cam.location=selected[0];cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=34;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
print('actual ground eye, visitor horizontal distance',selected[1],flush=True);s.render.filepath=str(R/f'northern-visitor-close-walk-{sys.argv[-1]}-private.png');bpy.ops.render.render(write_still=True)
