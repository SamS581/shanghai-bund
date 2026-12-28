"""Actual camera matched source-only far water rectangle. No photos projected."""
from pathlib import Path
import bpy,numpy as np,sys,json,runpy
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};variant=sys.argv[sys.argv.index('--')+1]
if variant!='prior':print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_far_river_source_balance_2004.py'))['apply'](variant)),flush=True)
s=bpy.context.scene;c=s.camera;s.render.resolution_x=900;s.render.resolution_y=360;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
W=lambda v:Vector((v[0],-v[2],v[1]))
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];A=np.array(q['cameraFrame']);c.location=W(C[i]);c.rotation_euler=W(A[2]).to_track_quat('-Z','Y').to_euler();c.data.lens=q['focalPx']/1500*36
 x0,x1,y0,y1=650,850,202,265
 s.render.border_min_x=x0/900;s.render.border_max_x=x1/900;s.render.border_min_y=1-y1/360;s.render.border_max_y=1-y0/360
 s.render.filepath=str(R/f'northern-far-water-{i}-{variant}-private.png');bpy.ops.render.render(write_still=True)
