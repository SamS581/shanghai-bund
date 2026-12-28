"""Actual physical scene at frozen native source camera position, no photo
overlay. Independent reserve views included before any selected geometry."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Matrix,Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1]
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];q={int(x['row']):x for x in json.loads((R/'mid-right-pier-native-source-camera-private.json').read_text())}[i];A=np.asarray(q['cameraFrame']);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s=bpy.context.scene;cam=s.camera;cam.location=Vector(B@C[i]);cam.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*q['focalPx']/440;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=440;s.render.resolution_y=440;s.render.resolution_percentage=100;s.render.use_border=False
if tag=='candidate':
 m=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_right_pier_lamp_2004.py'));report=m['build']();print(json.dumps(report),flush=True);(R/'mid-right-lamp-pier-trial-public.json').write_text(json.dumps(report,indent=2))
if tag=='continuous':
 import runpy
 m=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_continuous_edge_2004.py'));report=m['build_edge']();print(json.dumps(report),flush=True);(R/'mid-balcony-continuous-edge-trial-public.json').write_text(json.dumps(report,indent=2))
s.render.filepath=str(R/f'mid-right-pier-{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
