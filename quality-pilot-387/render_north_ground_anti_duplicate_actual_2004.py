"""Matched CP1308 source-camera actual, only non-overlapping ground candidate differs."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
P=Path.cwd();root=P/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x) for x in sys.argv[sys.argv.index('--')+1:]];assert len(rows)==1 and rows[0] in (72,85)
C={q['row']:q for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open())};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
for o in s.objects:
 if o.name.startswith('2004 sixth scenic far skyline supported ribbons'):o.hide_render=True
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
audit={}
audit['datum']=runpy.run_path(str(root/'build_signal_original_corridor_source_water_datum_2004.py'))['build'](True)
audit['footing']=runpy.run_path(str(root/'build_signal_original_corridor_farbank_stone_footing_2004.py'))['build'](True);assert audit['footing']['passedSpans']==[1]
audit['candidate']=runpy.run_path(str(P/'build_north_ground_anti_duplicate_2004.py'))['build']()
i=rows[0];q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
func=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));hidden,scope=func['cull'](c);audit['camera']=dict(row=i,location=list(c.location),rotation=list(c.rotation_euler),lens=c.data.lens,resolution=[880,560],samples=24,renderScope=scope)
s.render.filepath=str(P/f'north-ground-q{i}-actual-private.png')
print('actual ground only',i,audit['candidate'],scope,flush=True);bpy.ops.render.render(write_still=True);func['restore'](hidden)
(P/f'north-ground-q{i}-actual-audit-private.json').write_text(json.dumps(audit,indent=2));print('complete',i,flush=True)
