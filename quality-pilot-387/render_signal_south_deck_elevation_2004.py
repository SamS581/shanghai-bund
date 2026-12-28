"""Actual independent recorded camera rendering of physical stripe candidate."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};tag=sys.argv[sys.argv.index('--')+1]
if tag=='candidate':
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_south_deck_elevation_correction_2004.py'))['build']()),flush=True)
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_south_pavement_stripes_2004.py'))['build']()),flush=True)
s=bpy.context.scene;c=s.camera;s.render.resolution_x=900;s.render.resolution_y=360;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
W=lambda v:Vector((v[0],-v[2],v[1]));s.frame_set(85)
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='reserve';A=np.array(q['cameraFrame']);c.location=W(C[i]);c.rotation_euler=W(A[2]).to_track_quat('-Z','Y').to_euler();c.data.lens=q['focalPx']/1500*36;s.render.filepath=str(R/f'south-deck-elevation-{i}-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
