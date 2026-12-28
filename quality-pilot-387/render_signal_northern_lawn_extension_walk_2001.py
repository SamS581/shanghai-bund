"""Actual walking-height view toward the recovered lawn. Camera is supported
by real existing promenade geometry, not a reserved reference camera."""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-canopy-training-cameras-private.npz');P=np.load(R/'northern-lawn-extension-dusk-private.npz')['points'][:,[0,2,1]];target=P.mean(0);path=Q['C'][44:62];ix=np.argmin(np.linalg.norm(path[:,[0,2]]-target[[0,2]],axis=1));x,y,z=path[ix];f=Vector((x,-z,y+3));s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();support=None
for j in range(40):
 h,l,n,i,o,ma=s.ray_cast(deps,f,Vector((0,0,-1)),distance=13)
 if not h:break
 if n.z>.65 and l.z<y-.2 and any(k in o.name.lower()for k in ('paving','promenade','ground','floor','deck','stone','plaza','walk','upper path')):support=l;break
 f=l+Vector((0,0,-.02))
assert support is not None
cam=s.camera;cam.location=Vector((x,-z,support.z+1.65));aim=Vector((target[0],-target[2],target[1]+.35));cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(R/f'northern-lawn-extension-walk-{sys.argv[-1]}-private.png');bpy.ops.render.render(write_still=True)
