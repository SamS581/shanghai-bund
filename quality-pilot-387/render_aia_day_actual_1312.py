"""Actual AIA current-day facade experiment. Same physical geometry,
two material variants, one source appearance reserve (outside promenade)
and ordinary walking-eye positions. The street source surroundings are not
modeled, compare only visible tower masks."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'aia-day-1312-actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
Q=json.load(open(p/'north-context-mapillary-1214/aia-day-1294/day-actual-ref-1312/view-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.055;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 if key=='source-holdout':
  C=np.asarray(Q['cameraWorldM']);R=Matrix(Q['R']);H,W=Q['shape'];f=Q['F'];matched=True;variants=['base','nativeDay']
 else:
  z,lat=(-179.,1.1) if key=='walk-day' else (-154.,-1.6);lo=float(np.interp(z,E[:,0],E[:,2]));hi=float(np.interp(z,E[:,0],E[:,3]));assert lo<=lat<=hi;x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);T=np.array([575.,125.,-1200.]);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));H,W=640,1024;f=W/(2*np.tan(np.deg2rad(82/2)));matched=False;variants=['base','nativeDay'] if key=='walk-day' else ['nativeDay']
 for v in variants:
  os.environ['BUND_RAFFLES_NATIVE_DAY']='0';os.environ['BUND_AIA_NATIVE_DAY']='1' if v=='nativeDay' else '0';os.environ['BUND_RAFFLES_VISIBLE']='1';os.environ['BUND_LOT91_VISIBLE']='1';os.environ['BUND_INTERMEDIATE_VISIBLE']='1'
  s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100;mode_setup('day');apply_optional_mode('day',enable_near=not matched,enable_day_ground=not matched);toggle_day_proxy_804(ds,True);set_route_sky_766(float(C[2]),'day',True);bpy.app.driver_namespace['apply_selected_923']('day')
  for ob in bpy.data.objects:
   if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','visitor ','Crowd ')):ob.hide_render=True
  cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*f/W;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
  file=d/(key+'-'+v+'.png')
  if file.exists() and file.stat().st_size>10000 and file.with_name(file.stem+'-report.json').exists():print('reuse completed exact test',file,flush=True);continue
  s.render.filepath=str(file);pass_path(outs,d/(key+'-'+v));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  (d/(key+'-'+v+'-report.json')).write_text(json.dumps({'case':key,'variant':v,'actual':True,'matchedSourceAppearanceReserve':matched,'cameraWorldM':C.tolist(),'resolution':[W,H],'seconds':time.time()-t,'limits':'Fixed structure and physical materials. Outside-route camera source surroundings incomplete; only source-visible facade target regions score. Walking views unmatched.'},indent=2));print('1312',key,v,flush=True)
