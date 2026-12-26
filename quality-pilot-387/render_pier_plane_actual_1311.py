"""Actual same-camera fixed whole-photo reserve comparison of three
independently audited near stone pier offsets. Crowd hidden in both variants
for static geometry fairness; no synthetic camera image warps."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'pier-plane-audit-1309';qdir=d/'actual-ref-1311';out=d/'actual-1311';out.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'))
cases=json.load(open(qdir/'cases-private.json'));keys=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for q in cases:
 k=str(q['index'])
 if keys and k not in keys:continue
 C=Vector(q['C']);R=Matrix(q['RworldToCamera']);W=q['size'];s.render.resolution_x=s.render.resolution_y=W
 for v in ['base','candidate']:
  os.environ['BUND_PIER_PLANES']='1' if v=='candidate' else '0';mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);set_route_sky_766(float(C.z),'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
  for ob in bpy.data.objects:
   if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','synthetic visitor')):ob.hide_render=True
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*q['focalPx']/W;cam.data.clip_end=5000;cam.data.shift_x=cam.data.shift_y=0.
  f=out/(k+'-'+v+'.png');report=f.with_name(f.stem+'-report.json')
  if f.exists() and f.stat().st_size>10000 and report.exists():continue
  s.render.filepath=str(f);pass_path(outs,out/(k+'-'+v));t=time.time();bpy.context.view_layer.update();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000;report.write_text(json.dumps({'case':k,'variant':v,'actual':True,'wholePhotoWithheld':True,'cameraWorldM':list(C),'seconds':time.time()-t,'resolution':[W,W]},indent=2));print('1311 actual',k,v,flush=True)
