"""Actual Cycles renders at frozen training-source camera positions for
physical diffuse material calibration. Only training RGB guides global gain."""
import bpy,json,time,numpy as np,math
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';qa=p/'ground-calibration-446';src=(p/'render_benchmark.py').read_text();exec(compile(src.split('scene.render.use_persistent_data=True')[0],'benchmark_shared','exec'));lighting('dusk')
for o in bpy.data.objects:
 if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city','clipped geographic longitudinal','measured gap surface','synthetic visitor')):o.hide_render=True
exec(compile((p/'apply_paving_albedo_440.py').read_text(),'albedo440','exec'));set_albedo(True)
s=bpy.context.scene;s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.025;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100;M=Matrix(((1,0,0),(0,0,-1),(0,1,0)));rows=[]
for q in json.load(open(qa/'cases.json')):
 R=Matrix(q['rotationWorldToCamera']);cam=s.camera;cam.location=M@Vector(q['cameraWorldM']);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000;s.render.filepath=str(qa/(q['name']+'-render.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'name':q['name'],'seconds':time.time()-t,'actualRender':True});(qa/'render-report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
