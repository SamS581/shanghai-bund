"""Actual mapped-wall orthographic diagnostic, not background photos."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';tag=sys.argv[-1];d=json.load(open(R/'heritage-front-material-audit-private.json'));p=np.array(d['1651 178410323 wall2 observed dusk atlas']['faces'][0]['vertices']);a,b=p[:2];n=np.array(d['1651 178410323 wall2 observed dusk atlas']['faces'][0]['normal']);target=(a+b)/2;target[2]=p[2,2]-4.6
s=bpy.context.scene;c=s.camera;c.location=Vector(target+n*80);c.rotation_euler=Vector(-n).to_track_quat('-Z','Y').to_euler();c.data.type='ORTHO';c.data.ortho_scale=np.linalg.norm(b-a);c.data.shift_x=c.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.cycles.use_persistent_data=False;s.render.resolution_x=1024;s.render.resolution_y=234;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if tag in ('source','registered'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_asia_night_upper_source_2004.py'))['build'](registered=tag=='registered')),flush=True)
s.render.filepath=str(R/f'asia-upper-frontal-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
