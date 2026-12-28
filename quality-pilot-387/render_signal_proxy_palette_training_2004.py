"""Actual training-only physical renderer calibration for broader per-face
source-supported facade palette. No reserve pixels used in the material fit."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};s=bpy.context.scene;c=s.camera;s.frame_set(85)
s.render.resolution_x=750;s.render.resolution_y=300;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=20;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
W=lambda v:Vector((v[0],-v[2],v[1]))
for i in map(int,sys.argv[sys.argv.index('--')+1:]):
 q=cs[i];assert q['part']=='training';A=np.array(q['cameraFrame']);c.location=W(C[i]);c.rotation_euler=W(A[2]).to_track_quat('-Z','Y').to_euler();c.data.lens=q['focalPx']/1500*36;s.render.filepath=str(R/f'proxy-palette-train-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
