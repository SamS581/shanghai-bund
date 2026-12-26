"""Actual frozen native whole-photo river dusk reserve benchmark
and two translated on-route day/night walking-height views.
No heldout image data used for scene or material fitting."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
D=p/'metric-river-1127/holdout-1129';V=json.load(open(D/'views-1129-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);variant=os.environ.get('BUND_ALT_VARIANT','base');root=p/'metric-river-motion-1470-actual';root.mkdir(parents=True,exist_ok=True);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 if key.startswith('water-held-'):
  i=int(key.split('-')[-1]);q=V[i];assert q['role']=='holdout';mode='dusk';H,W=q['shape'];fx=fy=q['F'];cx=W/2;cy=H/2;R=Matrix(q['R']);C=Vector(q['C']);matched=True
 else:
  assert key in ('north-eye-day','south-eye-night');mode=key.split('-')[-1];z=-155. if key.startswith('north') else 230.;lat=.6;x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert E[0,0]<=z<=E[-1,0] and np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);fw=np.array([1.,-.17,0.]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W=768;H=512;fx=fy=W/(2*math.tan(math.radians(78)/2));cx=W/2;cy=H/2;matched=False
 for variant in ('phase0','phase1','phase2'):
  out=root/variant;out.mkdir(exist_ok=True)
  os.environ['BUND_RIVER_FFT_1468']='1';os.environ['BUND_RIVER_MOTION_PHASE_1470']=variant[-1];s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,mode=='day');sky=set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
  if mode=='night':
   primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True);sky={'mode':'night','sourceWestHaze786':True}
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update();err=[]
  for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
   wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*W-(fx*xx+cx),(1-v.y)*H-(fy*yy+cy)))
  assert max(err)<.15,err
  file=out/(key+'.png');rp=out/(key+'-report.json');
  if file.exists() and rp.exists() and file.stat().st_size>10000:continue
  s.render.filepath=str(file);pass_path(outs,out/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  (out/(key+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'mode':mode,'matchedWholePhotoReserve':matched,'cameraWorldM':list(C),'maxReprojectionErrorPx':max(err),'resolution':[W,H],'seconds':time.time()-t,'actual':True,'limits':'Actual same-camera temporal phase preview, source scale prior and inferred dispersion only; no exact source movement or realtime assertion. Same modeled 3D geometry in chosen mode.'},indent=2))
