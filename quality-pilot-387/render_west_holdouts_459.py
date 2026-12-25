"""Actual public dusk whole-panorama and two previous owner daytime color
holdouts. Camera calibration recovered from exact world/UV interchange.
No holdout pixels used in candidate projection. Keep only aggregate metrics."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_458.py').read_text(),'optional_modes','exec'))
arg=sys.argv[sys.argv.index('--')+1:];variant=arg[0];cases1=arg[1:];qa=p/'west-qa-459'/variant;qa.mkdir(parents=True,exist_ok=True);hold=json.load(open(p/'private-west-day-sources-457/holdout.json'))['sources']
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.025;s.render.resolution_percentage=100;report=[]
for label in cases1:
 mode='dusk' if label=='dusk' else 'day';mode_setup(mode);apply_optional_mode(mode);cam=s.camera
 for o in bpy.data.objects:
  if o.name.startswith('crowd CC0'):o.hide_render=True
 if label=='dusk':
  W=H=512;s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1.;cam.data.type='PERSP';cam.data.shift_x=cam.data.shift_y=0.;position('west',False)
 else:
  q=hold[int(label.split('-')[-1])];w,h=q['imageSize'];W=512;H=round(h*W/w);fx,fy,cx,cy=(np.asarray(q['intrinsicsNormalized'])*[W,H,W,H]).tolist();C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;cam.data.type='PERSP';cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36.*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000.;bpy.context.view_layer.update()
  errs=[]
  for xx,yy in [(0.,0.),(-.2,.1),(.2,-.1)]:
   v=world_to_camera_view(s,cam,M@(C+R.transposed()@Vector((xx*60,yy*60,60))));errs.append(math.hypot(v.x*W-(fx*xx+cx),(1-v.y)*H-(fy*yy+cy)))
  assert max(errs)<.15,errs
 f=qa/(label+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);row={'case':label,'variant':variant,'mode':mode,'actualRender':True,'seconds':time.time()-t,'resolution':[W,H]};report.append(row);(qa/'report.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
