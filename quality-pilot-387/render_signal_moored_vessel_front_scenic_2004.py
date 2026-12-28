"""Matched physical renderer diagnostic of decorative vessel fascia only."""
import bpy,sys,json,numpy as np,runpy
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1];cal={int(c['row']):c for c in json.loads((R/'moored-vessel-south-native-source-camera-private.json').read_text())};q=cal[i];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.asarray(q['cameraFrame']);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s=bpy.context.scene;c=s.camera;c.location=Vector(B@C[i]);c.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*q['focalPx']/1400;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;s.render.resolution_x=1120;s.render.resolution_y=680;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True
x0,x1,y0,y1=300,980,260,560;s.render.border_min_x=x0/1120;s.render.border_max_x=x1/1120;s.render.border_min_y=1-y1/680;s.render.border_max_y=1-y0/680
s.frame_set(85)
if tag=='candidate':
 r=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_moored_vessel_front_scenic_2004.py'))['build']('dusk');print(json.dumps(r),flush=True);(R/'moored-vessel-front-scenic-build-public.json').write_text(json.dumps(r,indent=2))
s.render.filepath=str(R/f'moored-vessel-front-scenic-{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
