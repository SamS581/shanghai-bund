"""Independent physical metric-spectrum water wave field vs unchanged matched physical base.
Three entire withheld photos, source pose fixed, no crowd, no scene save.
"""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x)for x in sys.argv[sys.argv.index('--')+1:]] or [72,85];C={q['row']:q for q in json.load(open(R/'original-corridor-middle-pudong-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
for ob in s.objects:
 if ob.name.startswith('2004 sixth scenic far skyline supported ribbons'):ob.hide_render=True
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));audit=[]
for variant in ('water-datum',):
 if variant=='water-datum':
  v=dict(datum=runpy.run_path(str(root/'build_signal_original_corridor_source_water_datum_2004.py'))['build'](True));v['footing']=runpy.run_path(str(root/'build_signal_original_corridor_farbank_stone_footing_2004.py'))['build'](True);print('new source-grounded bank footing',v['footing']['passedSpans'],flush=True)
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
  hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-middle-farbank-footing-{i}-actual-private.png');print('render static holdout',variant,i,scope,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);audit.append(dict(variant=variant,row=i,scope=scope))
(R/'original-corridor-middle-farbank-footing-ab-audit-private.json').write_text(json.dumps(dict(actualViews=audit,candidate=v,limits='Fixed whole-photo reserve source cameras, selected conditional water plane and independently qualified lower-bank geometry/texture, no new optical hues/emitters.'),indent=2))
