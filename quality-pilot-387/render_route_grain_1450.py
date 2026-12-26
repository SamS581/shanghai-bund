"""Actual multidirectional full-route physical measured PBR ground trial.
Fixed whole-photo source appearance reserves and translated walking-eyes.
Identical camera/geometry/lighting per variant, no fitting to reserve color."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'shared_route','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
d=p/'route-native-joints-1399';Q={q['case']:q for q in json.load(open(d/'holdout-1408/cases-private.json'))};E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);out=d/'actual-grain-1450';out.mkdir(exist_ok=True)
calfile=p/'north-context-1016/active-day-1104/original-granite-1336/swatch-1392/albedo-1392-public.json';calOK=calfile.exists() and bool(json.load(open(calfile)).get('qualifiedIndependentColoredSwatches',False))
candidate='calibrated' if calOK and os.getenv('BUND_ROUTE_TEST_CALIBRATED','0')=='1' else 'variation';s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.060;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'passes','exec'));outs=add_passes()
walks={
 'walk-north-day':(-169.,-.8,'day',-1.),
 'walk-central-dusk':(52.,1.,'dusk',1.),
 'walk-south-night':(232.,-1.2,'night',1.),
 'walk-plaza-day':(116.,1.4,'day',-1.)}
keys=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else list(Q)+list(walks)
for key in keys:
 if key in Q:
  q=Q[key];assert q['sourceRole']=='holdout';C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);W,H=q['resolution'];fx,fy,cx,cy=q['intrinsics'];mode='dusk';matched=True
 else:
  z,lat,mode,sign=walks[key];x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);t=float(np.clip(z+sign*25,E[0,0],E[-1,0]));fw=np.array([np.interp(t,E[:,0],E[:,1])-x,-1.2,t-z]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=960,640;fx=fy=W/(2*math.tan(math.radians(82)/2));cx=W/2;cy=H/2;matched=False
 variants=['grain']
 if os.getenv('BUND_ROUTE_EXTRA_BANDS','0')=='1' and key in ('reserve-02','reserve-04'):variants.insert(1,'bands')
 for v in variants:
  os.environ['BUND_ROUTE_PAVING_VARIANT']='calibrated';s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,mode=='day');sky=set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
  # Static appearance masks exclude dynamic people. Deliberately omit
  # anonymous visitors here rather than compare unmatched populations.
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
  rp.write_text(json.dumps({'case':key,'variant':v,'actual':True,'matchedWholeAppearanceReserve':matched,'walkingEye':not matched,'mode':mode,'cameraWorldM':list(C),'resolution':[W,H],'maxReprojectionPx':max(err),'seconds':time.time()-t,'limits':'Actual physical route material candidate, exact frozen camera and same scene; anonymous crowd excluded for static scene benchmark.'},indent=2));print('1450 actual',key,v,flush=True)
