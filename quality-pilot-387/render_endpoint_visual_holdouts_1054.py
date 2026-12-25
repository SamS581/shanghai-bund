"""Actual independent source-camera endpoint views and walking-height
translations, same geometry and mode settings before/after. No new
navigation; no photoreal claim."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
d=p/'endpoint-surface-1054-actual';d.mkdir(exist_ok=True);V={q['name']:q for q in json.load(open(p/'endpoint-native-1044/views-1044-private.json')) if q['role']=='holdout'};E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
variant=os.environ.get('BUND_ENDPOINT_VARIANT','base');keys=sys.argv[sys.argv.index('--')+1:];s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.055
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for k in keys:
 if k in V:
  q=V[k];C=np.array(q['C']);R=Matrix(q['R']);H0,W0=q['shape'];F=q['F'];W,H=700,425;matched=True;mode='dusk'
 else:
  assert k in ('north-eye','south-eye')
  z=-195. if k=='north-eye' else 287.;x=float(np.interp(z,E[:,0],E[:,1]));C=np.array([x,gy(x,z)+1.65,z]);assert E[0,0]<z<E[-1,0]
  target=np.array([13.,-.15,-254.]) if k=='north-eye' else np.array([105.,-.15,352.])
  fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=700,475;W0=W;F=W0/(2*math.tan(math.radians(68)/2));matched=False;mode='dusk'
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*F/W0;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 f=d/(k+'-'+variant+'.png');s.render.filepath=str(f);pass_path(outs,d/(k+'-'+variant));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
 (d/(k+'-'+variant+'-report.json')).write_text(json.dumps({'case':k,'variant':variant,'cameraWorldM':C.tolist(),'actual':True,'matchedReserveCamera':matched,'resolution':[W,H],'seconds':time.time()-t,'limits':'Source camera is wholly withheld; eye case is novel within surveyed envelope; extension visual only.'},indent=2))
