"""Actual close human-scale camera in the selected promenade scene."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';frame=int(sys.argv[-1]);d=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_scan_idle_motion_2004.py'))['build']();runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mapped_bank_trimmed_gap_2004.py'))['build']();s=bpy.context.scene;s.frame_set(frame);o=bpy.data.objects['2004 subtle scan idle visitor 00'];V=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lo,hi=V.min(0),V.max(0);c=(lo+hi)/2
C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];source=Vector((C[52,0],-C[52,2],C[52,1]));target=Vector((c[0],c[1],lo[2]+.76*(hi[2]-lo[2])));direction=source-target;direction.z=0;direction.normalize();cam=s.camera;cam.location=target+direction*2.7;cam.location.z=lo[2]+1.65;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=48;cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_x=600;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;s.cycles.samples=48;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.cycles.use_animated_seed=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.cycles.use_persistent_data=False;s.render.filepath=str(R/f'mapped-gap-trimmed-close-frame{frame}-actual-private.png');bpy.ops.render.render(write_still=True)
