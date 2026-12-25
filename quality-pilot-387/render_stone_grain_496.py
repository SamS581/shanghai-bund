"""Actual held-out comparison of unchanged geometry with/without native grain.
Plus translated normal eye-height view for visual judgement. Cameras/masks are
fixed and no held-out color enters texture creation."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text()
exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_483.py').read_text(),'optional_physical_mode','exec'))
exec(compile((p/'apply_stone_grain_496.py').read_text(),'optional_native_grain','exec'))
p=Path.cwd()/'quality-pilot-387';arg=sys.argv[sys.argv.index('--')+1:];cases={q['label']:q for q in json.load(open(p/'rail-holdout-493/cases-private.json'))};qa=p/'stone-grain-496-actual';qa.mkdir(exist_ok=True);report=[]
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=32;s.cycles.adaptive_threshold=.03;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
for label in arg:
 q=cases[label] if label in cases else cases['92.93-holdout'];cam=s.camera;C=Vector(q['C']);R=Matrix(q['RworldToCamera'])
 if label=='walk':
  C.y=gy(C.x,C.z)+1.65;C.x+=.7;C.z+=1.;a=math.radians(26);R=Matrix(((0,0,1),(-math.sin(a),-math.cos(a),0),(math.cos(a),-math.sin(a),0)))
 cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(95)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant,strength in [('baseline',0.),('candidate',.75)]:
  for n in knobs:n.inputs[0].default_value=strength
  file=qa/(label+'-'+variant+'.png');s.render.filepath=str(file);t0=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>5000
  r={'case':label,'variant':variant,'actual':True,'seconds':time.time()-t0,'resolution':[512,512]};report.append(r);(qa/'report.json').write_text(json.dumps(report,indent=2));print(r,flush=True)
