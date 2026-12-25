"""Actual holdout vendor comparison, toggle only new survey-specific fixtures."""
import bpy,json,time,sys,math
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'));exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_physical_mode','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
objs=[o for o in bpy.data.objects if o.name.startswith('561 ')];qa=p/'vendor-561-qa';out=p/'vendor-563-actual';out.mkdir(exist_ok=True);cases=json.load(open(qa/'cases-private.json'))
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=json.load(open(out/'report.json')) if '--resume' in sys.argv and (out/'report.json').exists() else []
for q in cases:
 if '--resume' in sys.argv and q['label']!='southern-holdout':continue
 C=Vector(q['C']);R=Matrix(q['RworldToCamera']);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*q['focalPx']/q['size'];cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 for variant in ['candidate']:
  if '--resume' in sys.argv and variant!='candidate':continue
  for o in objs:o.hide_render=(variant=='baseline')
  f=out/(q['label']+'-'+variant+'.png');s.render.filepath=str(f);pass_path(outnodes,out/f.stem);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
  report.append({'label':q['label'],'variant':variant,'actual':True,'seconds':time.time()-t,'resolution':[640,640]});(out/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
