"""Actual same-camera independent wider north skyline and translated
walk views, with as-built Lot91 mesh hidden/visible. Base physical scene and
all other selected provisional candidates identical. Source holdouts never
used for geometry or appearance fit."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-raffles-cells-1308-actual';d.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
V={q['name']:q for q in json.load(open(p/'north-context-mapillary-1214/lot91-1227/holdout-views-private.json'))};fresh={q['name']:q for q in json.load(open(p/'north-context-mapillary-1214/lot91-1227/reserve-1267/holdout-views-private.json'))};V.update(fresh);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=int(os.getenv('BUND_LOT91_SAMPLES','16'));s.cycles.adaptive_threshold=.045
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for k in keys:
 if k in V:
  q=V[k];C=np.array(q['C']);R=Matrix(q['R']);H,W=q['shape'];f=q['F'];mode='dusk';matched=True;variants=['combined']
 else:
  assert k in ('walk-dusk','walk-day','walk-night','walk-translated-dusk')
  mode=k.split('-')[-1];z=-154. if 'translated' in k else -179.;lat=-1.6 if 'translated' in k else 1.1;lo=float(np.interp(z,E[:,0],E[:,2]));hi=float(np.interp(z,E[:,0],E[:,3]));assert lo<=lat<=hi
  x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);T=np.array([575.,125.,-1200.]);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));H,W=640,1024;f=W/(2*np.tan(np.deg2rad(82/2)));matched=False;variants=['combined']
 for v in variants:
  os.environ['BUND_RAFFLES_CELLS']='1'
  os.environ['BUND_LOT91_VISIBLE']='1' if v=='combined' else '0';os.environ['BUND_RAFFLES_VISIBLE']='1' if v=='combined' else '0';os.environ['BUND_INTERMEDIATE_VISIBLE']='1' if v=='combined' else '0';os.environ['BUND_LOT91_LOWER']='1' if v=='combined' else '0';s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100
  mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,mode=='day');set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
  cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*f/W;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
  file=d/(k+'-'+v+'.png')
  if file.exists() and file.stat().st_size>10000 and file.with_name(file.stem+'-report.json').exists():print('reuse exact render',file,flush=True);continue
  s.render.filepath=str(file);pass_path(outs,d/(k+'-'+v));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  (d/(k+'-'+v+'-report.json')).write_text(json.dumps({'case':k,'variant':v,'mode':mode,'actual':True,'matchedWholePhotoReserve':matched,'cameraWorldM':C.tolist(),'resolution':[W,H],'seconds':time.time()-t,'limits':'True rendered fixed geometry. Combined fixed night/dusk physical skyline candidate and observed intermediate tower; translated walking eye no matched reference.'},indent=2));print('1308 actual',k,v,flush=True)
