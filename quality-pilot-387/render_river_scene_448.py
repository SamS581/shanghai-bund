"""Actual multi-mode walking-eye renders of same solid city and mapped
riverbank. One fixed geometry, mode-specific observed city source projection,
no moving camera-dependent textures."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_benchmark.py').read_text();exec(compile(src.split('scene.render.use_persistent_data=True')[0],'benchmark_shared','exec'))
s=bpy.context.scene;ma=bpy.data.materials;M=Matrix(((1,0,0),(0,0,-1),(0,1,0)));path=sorted([(q[2],q[0]) for q in m['splat']['routePointsM']]);zv=np.array([q[0] for q in path]);xv=np.array([q[1] for q in path]);refs={q['heading']:q for q in json.load(open(p/'reference-cases.json'))}
def gy(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def mode_setup(mode):
 lighting(mode)
 for name in ['vessel dark reflective glass','vessel blue mast light']:
  x=bpy.data.materials.get(name)
  if x:x.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=0 if mode=='day' else .25 if mode=='dusk' else 1.20
 for o in bpy.data.objects:
  if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city','clipped geographic longitudinal','measured gap surface','synthetic visitor')):o.hide_render=True
  if o.name.startswith(('solid east context','solid building','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support')):
   o.hide_render=bool(o.get("bund_replaced_by_physical",False))
   for i,old in enumerate(o.data.materials):
    if not old or not old.name.startswith('407 '):continue
    a=old.name.split(' ',3);new=f'{a[0]} {a[1]} {mode} {a[3]}'
    if ma.get(new):o.data.materials[i]=ma[new]
  if o.name in ('observed blue vendor display light','observed red vendor display light'):o.data.energy=0 if mode=='day' else 14 if 'blue' in o.name else 11
 if mode=='night':
  illum.inputs['Strength'].default_value=3.8
  for o in bpy.data.objects:
   if o.type=='LIGHT' and o.name.startswith('lamp light external'):o.data.energy=160
 # Mapped river terrain replaces the old small rectangular water object.
 if bpy.data.objects.get('river'):bpy.data.objects['river'].hide_render=True
qa=p/'river-scene-448';qa.mkdir(exist_ok=True);Q=[(229.18,'east','dusk'),(-175.,'east','dusk'),(229.18,'east','day'),(229.18,'east','night'),(100.,'north','dusk'),(100.,'south','dusk'),(121.4,'east','dusk')]
arg=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if arg:Q=[Q[int(i)] for i in arg]
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.025;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for z,head,mode in Q:
 mode_setup(mode);x=float(np.interp(z,zv,xv));P=[x,gy(x,z)+1.65,z];q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector(P);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
 name=f'river448-{z:g}-{head}-{mode}-512';s.render.filepath=str(qa/(name+'.png'));pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);report.append({'case':name,'mode':mode,'seconds':time.time()-t,'actualRender':True,'limits':'Same actual mapped OSM river bank, inferred land materials and volumes, source projection; no survey-complete or photoreal claim.'});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
