"""Source-calibrated static lawn validation at two withheld cameras.
Crop only the predeclared left-side lawn band; no camera fitting to reserves."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];s=bpy.context.scene;cam=s.camera;row=int(sys.argv[-2]);variant=sys.argv[-1];assert row in (52,53);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);M=B@A.T@np.diag([1,-1,-1]);cam.location=Vector(B@C[row]);cam.rotation_euler=Matrix(M).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=14;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=1300;s.render.resolution_y=976;s.render.resolution_percentage=100
s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=.43;s.render.border_min_y=.10;s.render.border_max_y=.59
s.render.filepath=str(R/f'northern-grass-reserve{row}-{variant}-private.png');bpy.ops.render.render(write_still=True)
(R/f'northern-grass-reserve{row}-{variant}-crop-private.json').write_text(json.dumps({'width':1300,'height':976,'border':[0,.43,.1,.59],'row':row}))
