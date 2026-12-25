"""Native calibrated perspective holdout benchmark for shared physical scene.
Prior whole-photo holdouts entirely excluded from source projections.
Uses exact pinhole intrinsics; checks synthetic point reprojection before actual
Cycles render. Render private derivatives locally, publish only aggregate metrics."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
arg=sys.argv[sys.argv.index('--')+1:];mode,variant=arg[:2];indices=[int(k) for k in arg[2:]];assert mode in ('day','night')
d=Path.cwd()/('private-'+mode+'-holdout');cfg=json.load(open(d/'manifest.json'));rows=[q for q in cfg['views'] if q['role']=='holdout'];assert len(rows)==(5 if mode=='day' else 2) and all(0<=k<len(rows) for k in indices)
qa=p/'north-day-holdout-473'/variant;qa.mkdir(parents=True,exist_ok=True);mode_setup(mode)
exec(compile((p/'mode_physical_switch_472.py').read_text(),'optional_modes','exec'));apply_optional_mode(mode,enable_near=False,enable_day_ground=False)
# Anonymous simulated crowds are not evaluated against real stationary visitors.
for o in bpy.data.objects:
 if o.name.startswith('crowd CC0'):o.hide_render=True
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.025;s.render.resolution_percentage=100;report=[]
for i in indices:
 q=rows[i];w,h=q['size'];W=512;H=round(h*W/w);K=np.asarray(q['K'],'f8');fx=float(K[0,0]*W/w);fy=float(K[1,1]*H/h);cx=float(K[0,2]*W/w);cy=float(K[1,2]*H/h)
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy
 R=Quaternion(q['quatWXYZ']).to_matrix();C=Vector(q['cameraWorldM']);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler()
 cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36.*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000.
 bpy.context.view_layer.update();err=[]
 for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
  wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*W-(fx*xx+cx),(1-v.y)*H-(fy*yy+cy)))
 assert max(err)<.15,err
 f=qa/f'{mode}-held-{i:02d}.png';s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
 item={'case':f'{mode}-held-{i:02d}','mode':mode,'variant':variant,'maxProjectionErrorPx':max(err),'resolution':[W,H],'seconds':time.time()-t,'actualRender':True};report.append(item);(qa/'report.json').write_text(json.dumps(report,indent=2));print(item,flush=True)
