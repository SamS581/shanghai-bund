"""Physical source-camera comparison of historical landmark night material."""
import bpy,numpy as np,sys,json,runpy
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';tag=sys.argv[-1];D=json.load(open(R/'heritage-night-public-references/hsbc-customs-combined-fit-private.json'));s=bpy.context.scene;c=s.camera;c.location=Vector(D['position']);Q=np.array(D['frame']);c.rotation_euler=Matrix(Q@np.diag([1,1,-1])).to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*D['parameters'][3]/1100;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=48;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.cycles.use_persistent_data=False;s.render.resolution_x=850;s.render.resolution_y=566;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if tag=='cleaned': print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_south_proxy_cleanup_2004.py'))['build']()),flush=True)
if tag=='projected': print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_historic_night_combined_2004.py'))['build']()),flush=True)
s.render.filepath=str(R/f'heritage-south-proxy-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
