"""Actual physical scene kiosk validation: frozen independent original capture
camera plus walking-eye translated views. No camera-dependent geometry."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_benchmark.py').read_text();exec(compile(src.split('scene.render.use_persistent_data=True')[0],'benchmark_shared','exec'));lighting('dusk')
for o in bpy.data.objects:
 if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city','clipped geographic longitudinal','measured gap surface','synthetic visitor')):o.hide_render=True
qa=p/'kiosk-qa-429';qa.mkdir(exist_ok=True);q=json.load(open(p/'ground-qa-419/08-cases.json'))[0];ref=q['view'];s=bpy.context.scene;cam=s.camera
M=Matrix(((1,0,0),(0,0,-1),(0,1,0)));path=sorted([(x[2],x[0]) for x in m['splat']['routePointsM']]);zv=np.array([x[0] for x in path]);xv=np.array([x[1] for x in path])
def gy(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
base=json.load(open(p/'reference-cases.json'));east=next(q for q in base if q['heading']=='east');cases2=[('heldout',ref['cameraWorldM'],ref['quatWXYZ'],q['fov'])]
for z,l in [(121.4,0),(122.4,-1.7)]:
 x=float(np.interp(z,zv,xv))+l;cases2.append((f'eye-{z:g}-{l:g}',[x,gy(x,z)+1.65,z],east['quatWXYZ'],82))
arg=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if arg:cases2=[cases2[int(i)] for i in arg]
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.02;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for label,P,quat,fov in cases2:
 R=Quaternion(quat).to_matrix();cam.location=M@Vector(P);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(fov)/2));cam.data.clip_end=5000
 name=f'kiosks-{label}.png';s.render.filepath=str(qa/name);pass_path(outnodes,qa/label);t=time.time();bpy.ops.render.render(write_still=True);report.append({'case':label,'seconds':time.time()-t,'actualRender':True,'limits':'Temporary observed vendor structures, solid model and front textures; not full geometry survey.'});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
