"""Actual fixed whole-photo holdout test using prior cached physical dusk scene.
Complete validated context plus independent source-forward calibrated skyline overlay candidate; previous packed scene is unchanged.
Per-camera scope used identically in all variants; no crowd for static test."""
import bpy,numpy as np,json,sys,runpy,os
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x)for x in sys.argv[sys.argv.index('--')+1:]] or [151,164]
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));audit=[]
for variant in ('forward-sky-cleanup','forward-sky-leaves','forward-sky-hedge'):
 if variant=='forward-sky-cleanup':
  v=runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_complete_2004.py'))['build']();print('new scoped proxy cleanup',v,flush=True)
  v=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']();print('bounded source canopy closure',v,flush=True)
  v=runpy.run_path(str(root/'build_signal_original_corridor_endpoint_context_2004.py'))['build']();print('visible endpoint context',v,flush=True)
  v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_forward_skyline_anchor_2004.py'))['build'](0.);print('forward source skyline',v,flush=True)
  v=runpy.run_path(str(root/'build_signal_original_corridor_forward_sky_conflict_cleanup_2004.py'))['build']();print('source sky conflict candidate',v,flush=True)
 if variant=='forward-sky-leaves':
  v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_canopy_leaf_surface_2004.py'))['build']();print('explicit inferred foliage surfaces',v,flush=True)
 if variant=='forward-sky-hedge':
  v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_hedge_band_2004.py'))['build']();print('source-constrained hedge band',v,flush=True)
 if variant=='forward-sky-cleanup' and os.environ.get('BUND_REUSE_FORWARD_CLEANUP')=='1':
  for i in rows:assert (R/f'original-corridor-sixth-forward-{i}-forward-sky-cleanup-actual-private.png').exists()
  audit.append(dict(variant=variant,rows=rows,reusedPreviouslyRendered=True));continue
 for i in (rows if variant=='forward-sky-cleanup' else [rows[0]]):
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
  hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-sixth-forward-{i}-{variant}-actual-private.png');print('render static holdout',variant,i,scope,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);audit.append(dict(variant=variant,row=i,scope=scope))
(R/'original-corridor-sixth-forward-sky-leaf-ab-audit-private.json').write_text(json.dumps(audit,indent=2))
