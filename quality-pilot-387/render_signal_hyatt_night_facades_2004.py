"""Actual physical night camera renders; source 06 training, 10 reserve."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
i=int(sys.argv[-2]);tag=sys.argv[-1];D=json.load(open(R/'night-reference-perspective-eye-calibrations-private.json'))[str(i)]
s=bpy.context.scene;c=s.camera;c.location=Vector(D['position']);Q=np.array(D['frame']);c.rotation_euler=Matrix(Q@np.diag([1,1,-1])).to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*D['parameters'][-2]/1008;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;s.render.resolution_x=1008;s.render.resolution_y=756;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if tag!='prior': print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_hyatt_night_facades_2004.py'))['build'](.95 if tag=='taper' else float(tag),taper=tag=='taper')),flush=True)
s.render.filepath=str(R/f'hyatt-night-reference-{i:02}-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
