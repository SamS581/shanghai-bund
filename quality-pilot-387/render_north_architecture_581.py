"""Actual matched whole-photo holdout and eye-level architecture renders.
No holdout color used in model or projector."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
variant=sys.argv[sys.argv.index('--')+1];d=p/'north-architecture-581-actual';qa=d/variant;qa.mkdir(exist_ok=True);cases=json.load(open(d/'cases-private.json'))['cases']
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
for z,lat in [(-175,1.)]:
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array([-81,26,-183])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));cases.append(dict(key='day-eye-175',cameraWorldM=C.tolist(),rotationWorldToCamera=R.tolist(),fov=80,z=z,dayEye=True))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100;report=[]
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
for q in cases:
 mode='day' if q.get('dayEye') else 'dusk';mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 # Moving-entourage instances must not contaminate architecture evaluation.
 for o in bpy.data.objects:
  if o.name.startswith('crowd CC0'):o.hide_render=not q.get('dayEye',False)
 cam=s.camera;C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.;bpy.context.view_layer.update()
 f=.5/math.tan(math.radians(q['fov'])/2);errs=[]
 for x,y in [(0.,0.),(.2,.1),(-.2,-.1)]:
  v=world_to_camera_view(s,cam,M@(C+R.transposed()@Vector((x*500,y*500,500))));errs.append(math.hypot(v.x-(.5+f*x),1-v.y-(.5+f*y))*640)
 assert max(errs)<.3,errs
 file=qa/(q['key']+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/q['key']);t=time.time();bpy.ops.render.render(write_still=True);r={'case':q['key'],'actual':True,'mode':mode,'seconds':time.time()-t,'maxProjectionErrorPx':max(errs)};report.append(r);(qa/'report.json').write_text(json.dumps(report,indent=2));print(r,flush=True)
