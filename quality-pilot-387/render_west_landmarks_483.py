"""Render same two reserved source-camera views with exact calibration."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_483.py').read_text(),'optional_physical_mode','exec'))
a=sys.argv[sys.argv.index('--')+1:];variant=a[0];indices=[int(x) for x in a[1:]]
d=p/'west-landmarks-holdout-483';qa=d/variant;qa.mkdir(exist_ok=True);rows=json.load(open(d/'cases.json'));mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith('crowd CC0'):o.hide_render=True
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.03;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100;report=[]
for i in indices:
 q=rows[i];cam=s.camera;C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.;bpy.context.view_layer.update()
 f=.5/math.tan(math.radians(q['fov'])/2);errs=[]
 for x,y in [(0.,0.),(.2,.1),(-.2,-.1)]:
  v=world_to_camera_view(s,cam,M@(C+R.transposed()@Vector((x*500,y*500,500))))
  errs.append(math.hypot(v.x-(.5+f*x),1-v.y-(.5+f*y))*512)
 assert max(errs)<.15,errs
 file=qa/(q['key']+'.png');s.render.filepath=str(file);t=time.time();bpy.ops.render.render(write_still=True);r={'case':q['key'],'actual':True,'seconds':time.time()-t,'maxProjectionErrorPx':max(errs)};report.append(r);(qa/'report.json').write_text(json.dumps(report,indent=2));print(r,flush=True)
