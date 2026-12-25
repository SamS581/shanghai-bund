"""Actual paired independent camera renders of selected physical scene and
static native photographic mesh variants. No heldout color input."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_modes','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
exec(compile((p/'apply_skyline_landmarks_510.py').read_text(),'skyline_candidate','exec'))
# Protect globals overwritten by source snippet.
s=bpy.context.scene;p=Path.cwd()/'quality-pilot-387';args=sys.argv[sys.argv.index('--')+1:];variants=args[0].split(',');labels=args[1:]
cases={q['label']:q for q in json.load(open(p/'skyline-holdouts-506/cases-private.json'))}
qa=p/'skyline-actual-506';qa.mkdir(exist_ok=True);report=json.load(open(qa/'report.json')) if (qa/'report.json').exists() else []
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
for label in labels:
 q=cases[label];cam=s.camera;C0=Vector(q['C']);R=Matrix(q['RworldToCamera']);cam.location=M@C0;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(85)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant in variants:
  skyline_sweep_mode_506(variant);file=qa/(label+'-'+variant+'.png')
  if file.exists() and file.stat().st_size>5000:continue
  s.render.filepath=str(file);t0=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>5000
  report.append({'case':label,'variant':variant,'actual':True,'seconds':time.time()-t0});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
