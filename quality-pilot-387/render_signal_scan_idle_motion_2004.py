"""Actual walking-height westward physical view. No image background."""
import bpy,numpy as np,sys,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-3]);frame=int(sys.argv[-2]);tag=sys.argv[-1];C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];s=bpy.context.scene;c=s.camera;deps=bpy.context.evaluated_depsgraph_get();W=lambda q:Vector((q[0],-q[2],q[1]));loc=W(C[i])+Vector((0,0,2.));g=None
for _ in range(35):
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
 loc=l+Vector((0,0,-.025))
assert g is not None
c.location=g+Vector((0,0,1.65));o=bpy.data.objects['1651 Asia and Club licensed reference geometry'];V=np.asarray([tuple(o.matrix_world@x.co)for x in o.data.vertices]);target=Vector((np.quantile(V[:,0],.90),np.median(V[:,1]),np.quantile(V[:,2],.70)));a=target-c.location;a.z=.055*a.length;c.rotation_euler=a.to_track_quat('-Z','Y').to_euler()
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=25;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if tag=='motion':
 r=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_scan_idle_motion_2004.py'))['build']()
 print(json.dumps(r),flush=True);s.frame_set(frame)
s.render.filepath=str(R/f'scan-idle-frame{frame}-walk{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
