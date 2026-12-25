"""Actual north endpoint stair tests: frozen whole-photo source camera,
and validated walking-height dusk/night camera. 819 visible only in
candidate; same physical base and same atmosphere for each pair."""
import bpy,json,numpy as np,math,sys,time
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'))
qa=p/'north-plaza-820-actual';q=json.load(open(qa/'case-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
cases=[dict(name='holdout',C=q['C'],R=q['R'],fov=q['fov'],mode='dusk',walk=False)]
z=-195.;lat=-.55;assert E[0,0]<=z<=E[-1,0];assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);target=np.array([-5.,-1.,-207.]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw])
for mode in ('dusk','night'):cases.append(dict(name='eye-'+mode,C=C.tolist(),R=R.tolist(),fov=94,mode=mode,walk=True))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
initialCrowd={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor'))};add=[o for o in bpy.data.objects if o.name.startswith('819 ')]
assert add,'must stage 819 in same physical scene'
for q in cases:
 for kind in ('base','physical'):
  name=q['name']+'-'+kind
  if args and name not in args:continue
  mode=q['mode'];C=Vector(q['C']);R=Matrix(q['R']);mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);sky=set_route_sky_766(float(C.z),mode,True)
  if mode=='night':
   primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True);sky={'mode':'night','westHaze786':True}
  for nm,hidden in initialCrowd.items():bpy.data.objects[nm].hide_render=hidden if q['walk'] else True
  for o in add:o.hide_render=(kind=='base')
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
  bpy.context.view_layer.update();file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  report.append({'case':name,'actual':True,'cameraWorldM':list(C),'mode':mode,'walkingEnvelopeVerified':q['walk'],'sky':sky,'seconds':time.time()-t,'resolution':[640,640],'limits':'Source camera reserved independent full photo. Separate eye-height actual camera inside prior conservative walk envelope. New terrace inferred along observed geometry outside permitted corridor.'});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
