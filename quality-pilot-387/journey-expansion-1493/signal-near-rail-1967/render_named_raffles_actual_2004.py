"""Actual named fixed pair and physically joined local foundation, exact CP1308 source pose."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
P=Path.cwd();root=P/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x) for x in sys.argv[sys.argv.index('--')+1:]];assert len(rows)==1 and rows[0] in (72,85)
# Repeat exact physical gate as part of actual; retains prior scene and only
# adds 15m local source ground. No broad CP1322 terrain or unassociated B.
runpy.run_path(str(P/'audit_named_raffles_local_triangulated_native.py'));gate=json.load((P/'named-raffles-local-native-triangulated-audit-private.json').open());assert gate['passPhysicalAndSourceDepth']
v=runpy.run_path(str(P/'build_named_raffles_towers_2004.py'))['build']()
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
i=rows[0];q=next(q for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()) if q['row']==i);assert q['part']=='holdout';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
func=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));hidden,scope=func['cull'](c)
s.render.filepath=str(P/f'named-raffles-q{i}-actual-private.png');print('actual fixed map twin tower pair only',i,v,scope,flush=True);bpy.ops.render.render(write_still=True);func['restore'](hidden)
(P/f'named-raffles-q{i}-actual-audit-private.json').write_text(json.dumps(dict(candidate=v,camera=dict(row=i,location=list(c.location),rotation=list(c.rotation_euler),lens=c.data.lens,resolution=[880,560],samples=24,renderScope=scope),passedNativeGate=True,limits='Only named fixed pair and source-qualified local foundation, exact prior water/footing, no other scene changes.'),indent=2));print('completed',i,flush=True)
