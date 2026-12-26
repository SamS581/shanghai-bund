"""Actual physical directory fixture experiment. Identical camera/mode/
scene per off/on comparison, fixed whole-panorama reserve source masks;
novel day/night walking-eye views. No source photos used in fitting here.
"""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';d=p/'wayfinding-1425';S=json.load(open(d/'scene-1431-public.json'));assert S['constructedPanels']>0,'No audited absent directory constructed'
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'shared_route','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
Q={q['case']:q for q in json.load(open(d/'appearance-reserve-1432/cases-1432-private.json'))};F={q['candidateAxis']:q for q in json.load(open(d/'planes-1429/wayfinding-planes-1429-private.json'))};E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);out=d/'actual-1432';out.mkdir(exist_ok=True);s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.06;s.render.resolution_percentage=100;exec(compile((p/'actual_render_passes_417.py').read_text(),'passes','exec'));outputs=add_passes()
walks={'directory-03-walk-night':(3,'night',-1.1,-4.0),'directory-33-walk-day':(33,'day',-.9,4.)}
keys=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else list(Q)+list(walks)
available={r['candidateAxis'] for r in S['rows']}
for key in keys:
 if key in Q:
  q=Q[key];assert q['sourceRole']=='holdout';j=q['candidateAxis'];mode='dusk';C=Vector(q['cameraWorldM']);R=Matrix(q['RworldToCamera']);W,H=q['resolution'];fx,fy,cx,cy=q['intrinsics'];matched=True
 else:
  j,mode,lat,dz=walks[key];target=np.asarray(F[j]['cornersWorldM']).mean(0);z=float(target[2]+dz);x=float(np.interp(z,E[:,0],E[:,1]))+lat;assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);C=Vector((x,gy(x,z)+1.65,z));fw=target-np.asarray(C);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=960,640;fx=fy=W/(2*math.tan(math.radians(72)/2));cx=W/2;cy=H/2;matched=False
 if j not in available:continue
 for v in ('off','on'):
  os.environ['BUND_SOURCE_WAYFINDING']=str(int(v=='on'));s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,mode=='day');set_route_sky_766(float(C.z),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
  for ob in bpy.data.objects:
   if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','visitor ','Crowd ')):ob.hide_render=True
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update();err=[]
  for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
   wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));uv=world_to_camera_view(s,cam,wp);err.append(math.hypot(uv.x*W-(fx*xx+cx),(1-uv.y)*H-(fy*yy+cy)))
  assert max(err)<.15,err
  file=out/(key+'-'+v+'.png');rp=file.with_name(file.stem+'-report.json')
  if file.exists() and rp.exists() and file.stat().st_size>8000:continue
  s.render.filepath=str(file);pass_path(outputs,out/(key+'-'+v));t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>8000;rp.write_text(json.dumps({'actual':True,'case':key,'variant':v,'candidateAxis':j,'mode':mode,'matchedWholePhotoReserve':matched,'walkingEye':not matched,'reprojectionMaxPx':max(err),'seconds':time.time()-t},indent=2));print('1432 actual',key,v,flush=True)
