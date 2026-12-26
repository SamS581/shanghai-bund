"""Actual same-pose native reserve crop and walking-eye benchmark of the
physically shaded rectangular paving alternative. Existing surface vs new
locally gated geometry-independent material. No source image reprojection."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';base=p/'north-context-1016/active-day-1104/original-granite-1336';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
D=Path.cwd()/'private-day-holdout';V=json.load(open(D/'manifest.json'))['views'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);refs={q['case']:q for q in json.load(open(base/'refs-1340/refs-private.json'))};out=base/'actual-1385';out.mkdir(exist_ok=True);keys=sys.argv[sys.argv.index('--')+1:];s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
calfile=base/'swatch-1392/albedo-1392-public.json';calOK=calfile.exists() and json.load(open(calfile)).get('qualifiedIndependentColoredSwatches',False)
for key in keys:
 if key in refs:
  q=dict(V[refs[key]['sourceIndex']]);assert q['role']=='holdout' and q['provenance']=='public';fix=json.load(open(p/'day-pose-1138/poses-1138-private.json'))[str(refs[key]['sourceIndex'])];q.update({'cameraWorldM':fix['cameraWorldM'],'quatWXYZ':fix['quatWXYZ']});W,H=q['size'];K=np.asarray(q['K'],'f8');fx=K[0,0];fy=K[1,1];cx=K[0,2];cy=K[1,2];R=Quaternion(q['quatWXYZ']).to_matrix();C=Vector(q['cameraWorldM']);matched=True;x0,y0,x1,y1=refs[key]['cropNativePx'];s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=1-y1/H;s.render.border_max_y=1-y0/H;variants=['base','rectangle','rect-stripes']+(['rect-calibrated'] if calOK else [])
 else:
  assert key in ('walk-north','walk-side');z,lat=(112.,-1.4) if key=='walk-north' else (118.,1.3);x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);fw=np.array([575.,125.,-1200.])-np.asarray(C);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=1024,640;fx=W/(2*math.tan(math.radians(82)/2));fy=fx;cx=W/2;cy=H/2;matched=False;s.render.use_border=False;variants=['base','rect-stripes']+(['rect-calibrated'] if calOK else [])
 for v in variants:
  os.environ['BUND_DAY_NORTH_CLEAN']='1';os.environ['BUND_MEASURED_RECT_PAVING']='0' if v=='base' else '1';os.environ['BUND_MEASURED_RECT_STRIPES']='1' if v in ('rect-stripes','rect-calibrated') else '0';os.environ['BUND_MEASURED_RECT_ALBEDO']='1' if v=='rect-calibrated' else '0'
  s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,True);set_route_sky_766(float(C.z),'day',True);bpy.app.driver_namespace['apply_selected_923']('day')
  for ob in bpy.data.objects:
   if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','synthetic visitor')):ob.hide_render=True
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000
  f=out/(key+'-'+v+'.png');report=f.with_name(f.stem+'-report.json')
  if f.exists() and f.stat().st_size>5000 and report.exists():continue
  s.render.filepath=str(f);pass_path(outs,out/(key+'-'+v));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000;report.write_text(json.dumps({'case':key,'variant':v,'actual':True,'sameSourceCameraCrop':matched,'cropNativePx':refs[key]['cropNativePx'] if matched else None,'sourceFullSize':[W,H],'cameraWorldM':list(C),'seconds':time.time()-t,'limits':'Geometry control center on registered source; appearance reserve. Actual native render tile or unmatched walking-eye render.'},indent=2));print('1385 actual',key,v,flush=True)
