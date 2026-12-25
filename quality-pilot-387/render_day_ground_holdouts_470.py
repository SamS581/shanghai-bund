"""Render four independently held-out native day ground photographs, with
the diffuse-gain switch only differing between baseline and candidate."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_468.py').read_text(),'optional_physical_mode','exec'))
a=sys.argv[sys.argv.index('--')+1:];variant=a[0];indices=[int(x) for x in a[1:]]
d=Path('day-plaza-data-304/day-ground-qa-304');qa=p/'day-ground-holdouts-470'/variant;qa.mkdir(parents=True,exist_ok=True);rows=json.load(open(d/'cases.json'))[:4];mode_setup('day');apply_optional_mode('day',enable_near=False,enable_day_ground=variant=='candidate')
for o in bpy.data.objects:
 if o.name.startswith('crowd CC0'):o.hide_render=True
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.035;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100;report=[]
for i in indices:
 q=rows[i];cam=s.camera;v=q['view'];C=Vector(v['cameraWorldM']);R=Quaternion(v['quatWXYZ']).to_matrix();cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 file=qa/(q['label']+'.png');s.render.filepath=str(file);t=time.time();bpy.ops.render.render(write_still=True);r={'case':q['label'],'actual':True,'seconds':time.time()-t,'variant':variant};report.append(r);(qa/'report.json').write_text(json.dumps(report,indent=2));print(r,flush=True)
