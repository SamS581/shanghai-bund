"""Actual same-camera sky/water comparison with corrected regional deck."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('sky','sky-water','sky-water-v2')
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup'):runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']()
audit=runpy.run_path(str(root/'build_signal_original_corridor_dusk_sky_water_2004.py'))['build'](mode!='sky',2 if mode=='sky-water-v2' else 1)
(R/f'original-corridor-next-{mode}-audit-private.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)
cs={q['row']:q for q in json.load(open(R/'original-corridor-next-reserve-cameras-private.json'))}
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-next-{mode}-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
