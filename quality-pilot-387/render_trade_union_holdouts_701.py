"""Actual same-camera physical-scene renders of predeclared whole-photo
holdouts focused on unobstructed Trade Union stepped facade. Reference
images are not opened by renderer."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
variant=sys.argv[sys.argv.index('--')+1];qa=p/'trade-union-holdouts-695'/variant;qa.mkdir(parents=True,exist_ok=True);cases=json.load(open(p/'trade-union-holdouts-695/cases-private.json'));rows=[]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.render.resolution_percentage=100;s.render.resolution_x=s.render.resolution_y=512
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
for q in cases:
 if len(sys.argv)>sys.argv.index('--')+2 and q['key'] not in sys.argv[sys.argv.index('--')+2:]:continue
 assert q['role']=='holdout';C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);FOV=q['fov'];mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
 for o in bpy.data.objects:
  if o.name.startswith('crowd CC0'):o.hide_render=True
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.;bpy.context.view_layer.update();f=.5/math.tan(math.radians(FOV)/2)
 err=[]
 for x,y in [(0,0),(.16,.1),(-.17,.08)]:
  v=world_to_camera_view(s,cam,M@(Vector(C)+Matrix(R).transposed()@Vector((500*x,500*y,500))));err.append(math.hypot(v.x-(.5+f*x),1-v.y-(.5+f*y))*512)
 assert max(err)<.3,err
 name=q['key'];file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 rows.append(dict(case=name,mode='dusk',actual=True,seconds=time.time()-t,resolution=512,maxProjectionErrorPx=max(err),independentHoldout=True));(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
