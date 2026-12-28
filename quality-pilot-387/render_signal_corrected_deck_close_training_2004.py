"""Actual training-only downward physical render with exact source optical
frame and corrected visible deck; no stripe added and no photo backdrop."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'corrected-deck-close-training-camera-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_south_deck_elevation_correction_2004.py'))['build']()),flush=True)
s.render.resolution_x=720;s.render.resolution_y=540;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
for i in (78,80,82):
 q=cs[i];assert q['part']=='training';A=np.array(q['cameraFrame']);c.location=Vector(B@C[i]);c.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/720;s.render.filepath=str(R/f'corrected-deck-close-training{i}-geometry-actual-private.png');bpy.ops.render.render(write_still=True)
