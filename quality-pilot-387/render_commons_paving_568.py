"""Actual common-camera comparisons of previous stone surface and CC0 daylight-inspired physical detail; geometry identical."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'));exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_physical_mode','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
knobs=[ma.node_tree.nodes for ma in bpy.data.materials if ma.name.startswith('physically tiled paving tile-') and ma.use_nodes and ma.node_tree.nodes.get('568 material style multiplier')]
qa=p/'intrinsic-paving-557-qa';out=p/'commons-paving-568-actual';out.mkdir(exist_ok=True);cases=[q for q in json.load(open(qa/'cases-private.json')) if q['maskPixels']>1000 and 'tile-07' in q['label']]
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
report=[]
for q in cases:
 C=Vector(q['C']);R=Matrix(q['RworldToCamera']);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*q['focalPx']/q['size'];cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 for variant,w in [('baseline',0.),('candidate',1.)]:
  for k in knobs:
   k['568 material style multiplier'].inputs[0].default_value=.90*w;k['568 shallow stone joints'].inputs['Strength'].default_value=.72*w
   old=k.get('Native grain diffuse multiplier 496')
   if old:old.inputs[0].default_value=.75*(1-w)
  f=out/(q['label']+'-'+variant+'.png');s.render.filepath=str(f);pass_path(outnodes,out/f.stem);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
  report.append({'label':q['label'],'variant':variant,'actual':True,'seconds':time.time()-t,'resolution':[512,512]});(out/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
