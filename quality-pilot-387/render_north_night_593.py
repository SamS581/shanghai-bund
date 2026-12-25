"""Actual translated night comparisons for corrected north landmarks, plus
optional reserved dusk view to check hipped roof silhouette. Source night
photo informs textures but is not represented as independent validation."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
args=sys.argv[sys.argv.index('--')+1:];variant=args[0];qa=p/'north-night-593-actual'/variant;qa.mkdir(parents=True,exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);cases=[]
for z,lat in [(-175,1.),(-95,-1.)]:
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array([-81,27,-185])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));cases.append((f'eye-{z}-night',C,R,78,'night'))
if variant=='candidate':
 q=json.load(open(p/'north-architecture-581-actual/cases-private.json'))['cases'][1];cases.append(('holdout-1-dusk',np.array(q['cameraWorldM']),np.array(q['rotationWorldToCamera']),q['fov'],'dusk'))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[]
for name,C,R,FOV,mode in cases:
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 for o in bpy.data.objects:
  if o.name.startswith('crowd CC0') and mode=='dusk':o.hide_render=True
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 f=qa/(name+'.png');s.render.filepath=str(f);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
 rows.append({'case':name,'actualRender':True,'mode':mode,'seconds':time.time()-t,'lightingToggle':mode=='night','limits':'Translated real scene render; no directly matching independent night photograph.'});(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
