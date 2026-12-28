"""Actual walk-height rendering from ray-supported audited positions.
Matched camera/frame; source scan textures only, no changes to human geometry."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A=Q['C'],Q['A'];s=bpy.context.scene;cam=s.camera;i=int(sys.argv[-2]);tag=sys.argv[-1];assert i in (52,54,56,58,60)
deps=bpy.context.evaluated_depsgraph_get();xy=C[i][[0,2]];loc=Vector((xy[0],-xy[1],C[i,1]+1.5));ground=None
for _ in range(35):
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):ground=l;break
 loc=l+Vector((0,0,-.025))
assert ground is not None
def W(v):return Vector((v[0],-v[2],v[1]))
direction=W(A[2]);direction.z=-.06;direction.normalize();cam.location=ground+Vector((0,0,1.65));cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.use_border=s.render.use_crop_to_border=False;s.render.filepath=str(R/f'northern-visitor-batch-walk-{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
