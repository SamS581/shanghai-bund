"""Actual frozen public whole-photo northern skyline DAY reserve benchmark
and two ordinary translated on-route day/night walking-height views.
No heldout image data used for scene or material fitting."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
D=Path.cwd()/'private-day-holdout';V=json.load(open(D/'manifest.json'))['views'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);variant=os.environ.get('BUND_ALT_VARIANT','base');out=p/'pearl-day-1280-actual'/variant;out.mkdir(parents=True,exist_ok=True);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.055;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 if key.startswith('held-'):
  i=int(key.split('-')[-1]);q=dict(V[i]);assert q['role']=='holdout' and q['provenance']=='public';fix=json.load(open(p/'day-pose-1138/poses-1138-private.json'))[str(i)];q.update({'cameraWorldM':fix['cameraWorldM'],'quatWXYZ':fix['quatWXYZ']});mode='day';W=768;w,h=q['size'];H=round(h*W/w);K=np.asarray(q['K'],'f8');fx=K[0,0]*W/w;fy=K[1,1]*H/h;cx=K[0,2]*W/w;cy=K[1,2]*H/h;R=Quaternion(q['quatWXYZ']).to_matrix();C=Vector(q['cameraWorldM']);matched=True
 else:
  assert key in ('north-eye-day','south-offset-day','pearl-eye-day','central-north-day');mode=key.split('-')[-1];z=-175. if key.startswith(('north','pearl')) else 55. if key.startswith('central') else 115.;lat=.6 if key.startswith(('north','pearl','central')) else -1.1;x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert E[0,0]<=z<=E[-1,0] and np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);fw=np.array([883.4889,180.,-251.6993] if key.startswith('pearl') else [110.,9.,-620.])-np.asarray(C);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W=768;H=512;fx=W/(2*math.tan(math.radians(70)/2));fy=fx;cx=W/2;cy=H/2;matched=False
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup(mode);apply_optional_mode(mode,enable_near=not matched,enable_day_ground=not matched);toggle_day_proxy_804(dayState,mode=='day');sky=set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
 for ob in bpy.data.objects:
  if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','visitor ','Crowd ')):ob.hide_render=True
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update();err=[]
 for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
  wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*W-(fx*xx+cx),(1-v.y)*H-(fy*yy+cy)))
 assert max(err)<.15,err
 file=out/(key+'.png')
 if file.exists() and file.stat().st_size>10000 and file.with_name(file.stem+'-report.json').exists():print('reuse completed exact test',file,flush=True);continue
 s.render.filepath=str(file);pass_path(outs,out/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (out/(key+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'mode':mode,'matchedPublicReserve':False,'registeredPublicAppearanceReserve':matched,'cameraWorldM':list(C),'maxReprojectionErrorPx':max(err),'resolution':[W,H],'seconds':time.time()-t,'actual':True,'limits':'Public appearance unseen in training, camera corrected with 5 geometric control points; not a fully untouched pose. Compare both physical variants at same corrected camera.'},indent=2))
