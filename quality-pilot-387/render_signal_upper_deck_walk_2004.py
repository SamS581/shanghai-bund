"""Actual 1.65m walking eye-height view from existing upper promenade
toward source-constrained stair-side deck. No new walk collision/nav."""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-landward-upper-deck-source-support-private.npz');F,N,base=Q['F'],Q['N'],Q['base'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();p=base+11.5*F+3.0*N;loc=Vector((p[0],-p[1],1));support=None
for _ in range(25):
 h,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
 if not h:break
 if n.z>.65 and 'upper path' in o.name.lower():support=l;break
 loc=l+Vector((0,0,-.025))
assert support is not None;cam=s.camera;cam.location=Vector((p[0],-p[1],support.z+1.65));target=base+11.5*F+8.8*N;aim=Vector((target[0],-target[1],support.z+.5));cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=22;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(R/f'northern-upper-deck-walk-{sys.argv[-1]}-private.png');bpy.ops.render.render(write_still=True)
