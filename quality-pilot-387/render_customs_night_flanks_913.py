"""Exact same approximate calibrated source camera for both versions.
2014 independent source colors do not appear in training atlases.
Street camera outside route; separately render real eye-height view."""
import bpy,sys,time,json,numpy as np,math
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';d=p/'customs-night-flanks-913-actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
Q=json.load(open(p/'customs-night-flank-909/camera-910-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in ['north-reserve','south-reserve','eye']:
 if args and key not in args:continue
 if key=='eye':
  z=48.;E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);lat=.8;assert np.interp(z,E[:,0],E[:,2])<lat<np.interp(z,E[:,0],E[:,3]);x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array([-47,19,116])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);focal=1500/(2*np.tan(np.deg2rad(65/2)))
 else:
  q=Q[key];assert q['accepted'];C=np.array(q['C']);R=np.array(q['R']);focal=q['focalPx']
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(float(C[2]),'night',True)
 primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True)
 for o in bpy.data.objects:
  if key!='eye' and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 for ma in bpy.data.materials:
  if ma.use_nodes:
   for n in ma.node_tree.nodes:
    if n.type=='VALUE' and n.name=='840 native day fixed facade':n.outputs[0].default_value=0.
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*focal/1500.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 reports=[]
 for variant in (['new'] if key=='eye' else ['base','new']):
  for ma in bpy.data.materials:
   if ma.use_nodes:
    for n in ma.node_tree.nodes:
     if n.type=='VALUE' and n.name=='912 physical night archive detail':n.outputs[0].default_value=float(n.get('weight',.8)) if variant=='new' else 0.
  name=key+'-'+variant;file=d/(name+'.png');bpy.context.view_layer.update();s.render.filepath=str(file);pass_path(outs,d/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  reports.append({'case':name,'actual':True,'cameraWorldM':C.tolist(),'approximatePublicCamera':key!='eye','walkingEye':key=='eye','seconds':time.time()-t});(d/(key+'-report.json')).write_text(json.dumps(reports,indent=2));print(reports[-1],flush=True)
