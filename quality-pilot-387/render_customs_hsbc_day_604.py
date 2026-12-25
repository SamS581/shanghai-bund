"""Actual physical day eye-height translated comparisons at same camera
locations and 640px standard exposure. Public day training photos are not
independent evaluation; separate representative walking views are unlabeled."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
variant=sys.argv[sys.argv.index('--')+1];qa=p/'customs-hsbc-day-604-actual'/variant;qa.mkdir(parents=True,exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
cases=[]
for z,lat,target in [(45,1.0,[-58,30,115]),(145,-1.2,[-56,29,150]),(220,1.2,[-56,30,156])]:
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array(target)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));cases.append((f'eye-{z}-day',C,R,78,'day'))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[]
for name,C,R,FOV,mode in cases:
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 f=qa/(name+'.png');s.render.filepath=str(f);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
 rows.append({'case':name,'actualRender':True,'mode':mode,'seconds':time.time()-t,'limits':'Actual translated walk camera, no matched independent day photograph.'});(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
