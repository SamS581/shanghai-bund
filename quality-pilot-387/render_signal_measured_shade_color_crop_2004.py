"""Actual calibrated render of the existing measured shade in two isolated
source views; frozen border includes both possible projection mismatches.
Only optional dusk shade material trial is applied."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Matrix,Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967'
i=int(sys.argv[-2]);tag=sys.argv[-1];assert i in (54,57)
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];q={int(x['row']):x for x in json.loads((R/'east-water-source-camera-private.json').read_text())}[i];A=np.asarray(q['cameraFrame']);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s=bpy.context.scene;cam=s.camera;cam.location=Vector(B@C[i]);cam.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*q['focalPx']/1200;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100
s.render.use_border=True;s.render.use_crop_to_border=True
# Fixed upper shade region, separately mark actual shade silhouettes after image is rendered.
x0,x1,y0,y1=(0,160 if i==54 else 260,185,305)
s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600
if tag in ('color','gradient'):
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/refine_signal_existing_measured_shade_colors_2004.py'));print(json.dumps(mod['apply_shades'](gradient=tag=='gradient')),flush=True)
s.render.filepath=str(R/f'measured-shade-{i}-{tag}-crop-private.png');bpy.ops.render.render(write_still=True)
