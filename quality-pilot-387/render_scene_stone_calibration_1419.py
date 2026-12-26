"""Actual on-scene calibration using source TRAIN cameras only.
Independent camera reserve of the training set tests transfer, then the
frozen whole-photo appearance reserve will test scene selection. No
candidate-dependent mask, no appearance-holdout fitting. Stone light
palette override in local physically shaded material, no geometry changes.
"""
import bpy,json,math,sys,os,time,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/scene-stone-calibration-1419';out=d/'actual';out.mkdir(exist_ok=True);Q=json.load(open(d/'cases-1419-private.json'));assert all(q['sourceRole']=='train' for q in Q)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'shared_route','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
variant=os.getenv('BUND_SCENE_STONE_VARIANT','swatch');assert variant in ('swatch','trained');rows=Q if variant=='swatch' else [q for q in Q if q['role']=='reserve'];cal=None
if variant=='trained':
 cal=json.load(open(d/'trained-albedo-1419-public.json'));assert cal['qualifiedTrainFit'];new=cal['candidateLightLinearAlbedo']
pal=bpy.data.materials['physically tiled paving tile-08'].node_tree.nodes['1385 original day stone palette on physical row factors']
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.050;s.render.resolution_percentage=100
for q in rows:
 key=q['case'];W,H=q['fullResolution'];fx,fy,cx,cy=q['intrinsics'];C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);x0,y0,x1,y1=q['cropNativeReducedPx']
 os.environ['BUND_DAY_NORTH_CLEAN']='1';os.environ['BUND_MEASURED_RECT_PAVING']='1';os.environ['BUND_MEASURED_RECT_STRIPES']='1';os.environ['BUND_MEASURED_RECT_ALBEDO']='1'
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=fx/fy;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=1-y1/H;s.render.border_max_y=1-y0/H;mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,True);set_route_sky_766(float(C.z),'day',True);bpy.app.driver_namespace['apply_selected_923']('day')
 old=list(pal.inputs[1].default_value)
 if variant=='trained':pal.inputs[1].default_value=(*new,1.)
 for ob in bpy.data.objects:
  if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','synthetic visitor')):ob.hide_render=True
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update()
 err=[]
 for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
  wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));uv=world_to_camera_view(s,cam,wp);err.append(math.hypot(uv.x*W-(fx*xx+cx),(1-uv.y)*H-(fy*yy+cy)))
 assert max(err)<.15,err
 f=out/(key+'-'+variant+'.png');report=f.with_name(f.stem+'-report.json')
 if f.exists() and f.stat().st_size>5000 and report.exists():continue
 s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000;report.write_text(json.dumps({'case':key,'variant':variant,'sourceRole':'train','calibrationRole':q['role'],'actual':True,'priorLightAlbedo':old,'usedLightAlbedo':list(pal.inputs[1].default_value),'usedDarkAlbedo':list(pal.inputs[2].default_value),'maxReprojectionPx':max(err),'seconds':time.time()-t,'limits':'Actual physical source training camera and fixed geometry; no whole appearance reserve.'},indent=2));print('1419 actual',key,variant,flush=True)
