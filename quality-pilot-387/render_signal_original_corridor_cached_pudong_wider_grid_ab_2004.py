"""Actual fixed whole-photo holdout test using prior cached physical dusk scene.
Optional source-only relief is added once; previous packed scene is unchanged.
Per-camera scope used identically in all variants; no crowd for static test."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x)for x in sys.argv[sys.argv.index('--')+1:]] or [158]
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-pudong-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s.render.resolution_x=1100;s.render.resolution_y=700;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));audit=[]
for variant in ('gridfilled','anchor'):
 if variant in ('gridfilled','anchor'):
  v=runpy.run_path(str(root/f'build_signal_original_corridor_sixth_pudong_skyline_{variant}_2004.py'))['build'](0.);print('new bounded source-depth grid',v,flush=True)
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
  hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-sixth-pudong-{i}-{variant}-actual-private.png');print('render static holdout',variant,i,scope,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);audit.append(dict(variant=variant,row=i,scope=scope))
 # Remove only this isolated mesh before testing the separate candidate.
 name='2004 sixth bounded Pudong source depth grid candidate';ob=bpy.data.objects.get(name);assert ob;bpy.data.objects.remove(ob,do_unlink=True);bpy.context.view_layer.update()
(R/'original-corridor-sixth-pudong-wider-grid-audit-private.json').write_text(json.dumps(audit,indent=2))
