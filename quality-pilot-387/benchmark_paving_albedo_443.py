"""Actual frozen whole-photo ground test of two material variants on same
physical model. Original photo-radiance texture vs de-lit reflectance.
No change of geometry, camera or lights. Render actual static masks."""
import bpy,json,sys,numpy as np,time,math
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';qa=p/'ground-qa-443';qa.mkdir(exist_ok=True);oldqa=p/'ground-qa-419';src=(p/'render_benchmark.py').read_text();exec(compile(src.split('scene.render.use_persistent_data=True')[0],'benchmark_shared','exec'));lighting('dusk')
for o in bpy.data.objects:
 if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city','clipped geographic longitudinal','measured gap surface','synthetic visitor')):o.hide_render=True
exec(compile((p/'apply_paving_albedo_440.py').read_text(),'albedo440','exec'))
cases2=[]
for t in ['08','09']:cases2.append(json.load(open(oldqa/(t+'-cases.json')))[0])
arg=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if arg:cases2=[cases2[int(i)] for i in arg]
s=bpy.context.scene;s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.02;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100
M=Matrix(((1,0,0),(0,0,-1),(0,1,0)));report=[]
for case in cases2:
 q=case['view'];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector(q['cameraWorldM']);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(case['fov'])/2));cam.data.clip_end=5000
 for name,enable in [('radiance',False),('albedo',True)]:
  set_albedo(enable);f=qa/(case['label']+'-'+name+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);report.append({'case':case['label'],'variant':name,'seconds':time.time()-t,'actualRender':True});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
