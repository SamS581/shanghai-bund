"""Actual physical promenade render of a sampled captured walking clip."""
from pathlib import Path
import bpy,numpy as np,sys,runpy
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
o,V,plan=runpy.run_path(str(root/'build_signal_real_mocap_walk_lane_2004.py'))['build']()
s=bpy.context.scene;cam=s.camera;C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];i=plan['routeIndex'];deps=bpy.context.evaluated_depsgraph_get()
g=np.array(plan['ground'])[24];p=np.array([C[i,0],-C[i,2],C[i,1]]);p[2]=g[2]+1.65;target=np.median(V[24],0);target[2]=g[2]+.95
# Fixed camera at the actual route, rather than a tracking studio camera.
cam.location=Vector(p);cam.rotation_euler=(Vector(target)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=25;cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_x=720;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.cycles.use_animated_seed=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
for pose in map(int,sys.argv[sys.argv.index('--')+1:]):
 frame=1+pose*24/20;s.frame_set(int(frame),subframe=frame-int(frame));bpy.context.view_layer.update();s.render.filepath=str(R/f'mocap-lane-pose{pose:02}-actual-private.png');bpy.ops.render.render(write_still=True)
