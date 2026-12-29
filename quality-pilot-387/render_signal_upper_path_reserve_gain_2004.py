"""Render source-matched physical ground training views. Existing selected
geometry unchanged; no candidate material or photographic overlay."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs=json.load(open(R/'upper-path-reserve-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85);variant=sys.argv[-1];assert variant in ('prior','candidate');print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_upper_path_spatial_gain_2004.py'))['build']()),flush=True) if variant=='candidate' else None
s.render.resolution_x=640;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=16;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
for q in cs:
 i=q['row'];assert q['part']=='reserve';A=np.array(q['cameraFrame']);c.location=Vector(B@C[i]);c.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/640;s.render.filepath=str(R/f'upper-path-reserve-{q["key"]}-{variant}-actual-private.png');print('render',q['key'],flush=True);bpy.ops.render.render(write_still=True)
