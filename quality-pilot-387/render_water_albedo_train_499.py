"""Training-only physical albedo calibration of turbid Huangpu water.
Render three calibrated source cameras at fixed 1x/2x diffuse reflectance;
preserve IOR, specularity, directional wave normals and all city geometry.
No heldout photo is loaded by this renderer."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text()
exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_483.py').read_text(),'optional_physical_mode','exec'))
cases={q['label']:q for q in json.load(open(p/'rail-route-sources-491/cases-private.json'))};qa=p/'water-albedo-499-train';qa.mkdir(exist_ok=True);report=[]
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
bs=bpy.data.materials['rough Huangpu water'].node_tree.nodes.get('Principled BSDF');base=np.asarray(bs.inputs['Base Color'].default_value)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
for label in ['-149.87-train','79.58-train','249.61-train']:
 q=cases[label];cam=s.camera;C=Vector(q['C']);R=Matrix(q['RworldToCamera']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(95)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant,gain in [('base',1.),('double',2.)]:
  rgb=base.copy();rgb[:3]*=gain;bs.inputs['Base Color'].default_value=tuple(rgb)
  file=qa/(label+'-'+variant+'.png');s.render.filepath=str(file);t0=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>5000
  report.append({'case':label,'variant':variant,'actual':True,'baseColor':rgb.tolist(),'seconds':time.time()-t0});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
