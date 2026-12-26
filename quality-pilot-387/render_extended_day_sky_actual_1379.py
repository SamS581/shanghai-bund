"""Actual same-pose physical renderer comparison of extended DAY camera sky.
Source appearance reserves excluded from fitting. Mode-isolated vendor and
Bund body candidates remain enabled identically in both variants."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
for name in ('smooth_route_sky_nodes_766.py','apply_east_day_transfer_804.py'):
 exec(compile((p/name).read_text(),name,'exec'))
dayState=install_day_proxy_804()
D=Path.cwd()/'private-day-holdout';V=json.load(open(D/'manifest.json'))['views'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
qdir=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363'
out=p/'north-context-1016/active-day-1104/extended-native-sky-1375/actual-1379';out.mkdir(exist_ok=True)
os.environ['BUND_DAY_NORTH_CLEAN']='1';os.environ['BUND_CLOUD_DETAIL']='1'
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=8;s.cycles.adaptive_threshold=.065;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
keys=sys.argv[sys.argv.index('--')+1:]
for key in keys:
 if key in ('held-00','held-03'):
  i=int(key.split('-')[-1]);q=dict(V[i]);assert q['role']=='holdout' and q['provenance']=='public';fix=json.load(open(p/'day-pose-1138/poses-1138-private.json'))[str(i)];q.update({'cameraWorldM':fix['cameraWorldM'],'quatWXYZ':fix['quatWXYZ']});W=768;w,h=q['size'];H=round(h*W/w);K=np.asarray(q['K'],'f8');fx=K[0,0]*W/w;fy=K[1,1]*H/h;cx=K[0,2]*W/w;cy=K[1,2]*H/h;R=Quaternion(q['quatWXYZ']).to_matrix();C=Vector(q['cameraWorldM']);matched=True
 elif key=='held-south':
  q=json.load(open(qdir/'south-held-02-pose-1363-private.json'));assert q['qualifiedGeometryOnly'] and q['appearanceReserve'];C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);W,H=1024,768;fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[W,H,W,H];matched=True
 else:
  assert key in ('walk-south','walk-north');z,lat,fw=(112.,1.3,np.array([.18,-.025,.98])) if key=='walk-south' else (-154.,-1.6,np.array([.35,-.025,-.94]));x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=960,640;fx=W/(2*math.tan(math.radians(90)/2));fy=fx;cx=W/2;cy=H/2;matched=False
 for v in ('base','extended'):
  os.environ['BUND_EXTENDED_DAY_SKY']='1' if v=='extended' else '0'
  s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,True);sky=set_route_sky_766(float(C[2]),'day',True);bpy.app.driver_namespace['apply_selected_923']('day')
  for ob in bpy.data.objects:
   if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','visitor ','Crowd ')):ob.hide_render=True
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update()
  err=[]
  for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
   wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));uv=world_to_camera_view(s,cam,wp);err.append(math.hypot(uv.x*W-(fx*xx+cx),(1-uv.y)*H-(fy*yy+cy)))
  assert max(err)<.15,err
  f=out/(key+'-'+v+'.png');rp=f.with_name(f.stem+'-report.json')
  if f.exists() and f.stat().st_size>8000 and rp.exists():continue
  s.render.filepath=str(f);pass_path(outs,out/(key+'-'+v));t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>8000
  rp.write_text(json.dumps({'case':key,'variant':v,'actual':True,'appearanceReserve':matched,'cameraWorldM':list(C),'resolution':[W,H],'maxReprojectionPx':max(err),'seconds':time.time()-t,'limits':'Actual physical renderer, only camera-visible sky image changed; fixed vendor/Bund state, no reserve appearance used.'},indent=2));print('1379 actual',key,v,flush=True)
