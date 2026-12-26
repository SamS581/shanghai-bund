"""Actual calibrated 2025 public photo reserve (outside route). Render
undistorted sensor; comparison warps observed photo to the exact sensor.
No source colors are used by this baseline. Also render a real walk pose."""
import bpy,sys,time,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';d=p/'customs-cc0-night-1165/independent-2014-actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
# Recover only requested packed texture channels for 1167 exposure comparison.
for im in bpy.data.images:
 for name in ('east-detail-night-911-rgba.png','north-side-night-911-rgba.png'):
  if name==im.name or im.name.startswith(name+'.'):
   target=p/'customs-night-flank-909'/name
   if not target.exists() and im.packed_file:
    target.write_bytes(im.packed_file.data);print('Recovered packed texture',name,target.stat().st_size,flush=True)
Q=json.load(open(p/'customs-night-flank-909/camera-944-private.json'));keys=sys.argv[sys.argv.index('--')+1:] or ['reserve','eye'];variant=os.getenv('BUND_ALT_VARIANT','base');D=d/variant;D.mkdir(exist_ok=True)
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 if key=='eye':
  z=48.;E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);lat=.8;assert np.interp(z,E[:,0],E[:,2])<lat<np.interp(z,E[:,0],E[:,3]);x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array([-47,19,116])-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);focal=1500/(2*np.tan(np.deg2rad(65/2)))
 else:
  assert key=='reserve';q=Q['north-reserve'];assert q['accepted'];C=np.array(q['C']);R=np.array(q['R']);focal=q['focalPx']
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(float(C[2]),'night',True);bpy.app.driver_namespace['apply_selected_923']('night')
 primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True)
 for o in bpy.data.objects:
  if key=='reserve' and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*focal/1500.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 bpy.context.view_layer.update();err=[]
 for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0,0)]:
  wp=M@(Vector(C)+Matrix(R).transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*768-(768/2+xx*focal*768/1500),(1-v.y)*512-(256+yy*focal*768/1500)))
 assert max(err)<.15,err
 dg=bpy.context.evaluated_depsgraph_get();diag=[]
 for px,py in [(266,170),(290,170),(235,320),(320,330),(384,440)]:
  local=np.array([(px-384)*1500/768/focal,(py-256)*1500/768/focal,1.]);ray=M@Vector(R.T@local);ray.normalize();hit,loc,norm,idx,obj,_=s.ray_cast(dg,cam.location,ray,distance=5000.)
  diag.append({'pixel':[px,py],'hit':bool(hit),'object':obj.name if hit else None,'distanceM':float((loc-cam.location).length) if hit else None})
 name=key+'.png';file=D/name;s.render.filepath=str(file);pass_path(outs,D/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (D/(key+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'actual':True,'cameraWorldM':C.tolist(),'resolution':[768,512],'matchedPhoto':key=='reserve','cameraCalibrationErrorPx':max(err),'diagnosticRays':diag,'seconds':time.time()-t},indent=2));print('1166 actual',key,diag,flush=True)
