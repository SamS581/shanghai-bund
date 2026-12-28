"""Actual translated sign inspection from physically supported upper path.
Not a matched photo; the locally independent source image is tested separately."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');G=np.load(R/'northern-lawn-sign-plane-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
top=G['top'];base=Q['C'][54][[0,2]];v=top[[0,2]]-base;v/=np.linalg.norm(v);p=base+1.7*v;loc=Vector((p[0],-p[1],1.5));ground=None
for _ in range(30):
 hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower() for k in ('upper path','upper promenade','upper deck','promenade paving')):ground=l;break
 loc=l+Vector((0,0,-.025))
assert ground is not None
cam=s.camera;cam.location=ground+Vector((0,0,1.65));target=Vector((top[0],-top[2],top[1]-1.2));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=1300;s.render.resolution_y=976;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
D=json.loads((R/'visitor-native-detail-selection-private.json').read_text());x0,y0,x1,y1=D['boundsNormalized'];s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=max(0,x0-.035);s.render.border_max_x=min(1,x1+.035);s.render.border_min_y=max(0,y0-.025);s.render.border_max_y=min(1,y1+.025)
s.render.filepath=str(R/f'northern-visitor-native-detail-{sys.argv[-1]}-private.png');bpy.ops.render.render(write_still=True)
