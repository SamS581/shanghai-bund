"""Actual same-camera independent heldout dusk photographs, plus translated
daytime eye-height views on the new upright measured Customs tower.
Physical scene only, not a generated image. Identical rendering parameters
within each comparison and matched actual calibration."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
variant=sys.argv[sys.argv.index('--')+1];qa=p/'customs-measured-tower-618-actual'/variant;qa.mkdir(parents=True,exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
baseCrowd={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith('crowd CC0')}
cases=[]
for q in json.load(open(p/'west-landmarks-holdout-483/cases.json'))[:2]:
 assert q['role']=='holdout';cases.append((q['key']+'-dusk',np.array(q['cameraWorldM']),np.array(q['rotationWorldToCamera']),q['fov'],'dusk',512))
if variant=='candidate':
 for z,lat,target in [(45,1.,[-58,30,115]),(145,-1.2,[-56,29,150])]:
  x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array(target)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));cases.append((f'eye-{z}-day',C,R,78,'day',640))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[]
for name,C,R,FOV,mode,n in cases:
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 for o in bpy.data.objects:
  if o.name in baseCrowd:o.hide_render=True if mode=='dusk' else baseCrowd[o.name]
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.;bpy.context.view_layer.update();f=.5/math.tan(math.radians(FOV)/2)
 err=[]
 for x,y in [(0,0),(.16,.1),(-.17,.08)]:
  v=world_to_camera_view(s,cam,M@(Vector(C)+Matrix(R).transposed()@Vector((500*x,500*y,500))));err.append(math.hypot(v.x-(.5+f*x),1-v.y-(.5+f*y))*n)
 assert max(err)<.3,err;s.render.resolution_x=s.render.resolution_y=n
 file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 rows.append(dict(case=name,mode=mode,actual=True,seconds=time.time()-t,resolution=n,maxProjectionErrorPx=max(err),independentHoldout=mode=='dusk'));(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
