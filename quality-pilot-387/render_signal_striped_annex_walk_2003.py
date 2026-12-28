"""Actual physical walking eye-height view toward measured striped annex."""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');G=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');c=Q['C'][51];x,y,z=c;loc=Vector((x,-z,y+3));s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();support=None
for _ in range(35):
 hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=13)
 if not hit:break
 if n.z>.65 and l.z<y-.2 and any(k in o.name.lower()for k in ('paving','promenade','floor','deck','stone','plaza','walk','upper path'))and not any(k in o.name.lower()for k in ('visitor','tree','rail','bench','cart')):support=l;break
 loc=l+Vector((0,0,-.025))
assert support is not None
cam=s.camera;cam.location=Vector((x,-z,support.z+1.65));p=G['centerXZ'];aim=Vector((p[0],-p[1],.75));cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(R/f'northern-striped-annex-walk-{sys.argv[-1]}-private.png');bpy.ops.render.render(write_still=True)
