"""Actual Cycles rendering of staged rear cap, held-out calibrated source
pose and independent walking-height translation. Geometry shared; day/dusk
test. Separate fresh run per base/candidate avoids state leaks."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
qa=p/'peace-rear-cap-978-actual';qa.mkdir(exist_ok=True);meta=json.load(open(p/'peace-rear-cap-977/reserve-978-private.json'))
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);variant=os.environ.get('BUND_CAP_VARIANT','base');args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.042;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key,mode in [('reserve','dusk'),('eye','day')]:
 if args and key not in args:continue
 if key=='reserve':
  C=np.array(meta['cameraWorldM']);R=Matrix(meta['R']);fov=108.;w,h=640,320;z=C[2]
 else:
  z=-82.5;lat=.8;x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array([-55,18,-200])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));fov=96.;w=h=640
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,mode=='day');set_route_sky_766(z,mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(fov)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 s.render.resolution_x=w;s.render.resolution_y=h;file=qa/f'{key}-{variant}.png';s.render.filepath=str(file);pass_path(outs,qa/f'{key}-{variant}');bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 report={'case':key,'variant':variant,'mode':mode,'actual':True,'cameraWorldM':C.tolist(),'resolution':[w,h],'seconds':time.time()-t,'limits':'Candidate cap on generic Peace Hotel rear geometry, not historic landmark. Reserve calibrated actual source, eye no exact matched reference.'};(qa/f'{key}-{variant}-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
