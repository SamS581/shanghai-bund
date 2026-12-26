"""Actual calibrated 2025 public photo reserve (outside route). Render
undistorted sensor; comparison warps observed photo to the exact sensor.
No source colors are used by this baseline. Also render a real walk pose."""
import bpy,sys,time,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';d=p/'modern-west-night-1187/actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
# Recover only requested packed texture channels for 1167 exposure comparison.
for im in bpy.data.images:
 for name in ('east-detail-night-911-rgba.png','north-side-night-911-rgba.png'):
  if name==im.name or im.name.startswith(name+'.'):
   target=p/'customs-night-flank-909'/name
   if not target.exists() and im.packed_file:
    target.write_bytes(im.packed_file.data);print('Recovered packed texture',name,target.stat().st_size,flush=True)

Q=json.load(open(p/'modern-west-night-1187/registration-1187-private.json'));qwide=p/'modern-west-night-1187/registration-wide-1188-private.json';Q+=([json.load(open(qwide))] if qwide.exists() else []);keys=sys.argv[sys.argv.index('--')+1:] or ['west-00','west-01'];variant=os.getenv('BUND_ALT_VARIANT','base');D=d/variant;D.mkdir(exist_ok=True)
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 q=Q[int(key[-2:])];assert q['fitAccepted'];C=np.array(q['cameraWorldM']);R=np.array(q['R']);focal=q['K'][0][0];w,h=q['size'];rw=768;rh=round(h*rw/w);s.render.resolution_x=rw;s.render.resolution_y=rh
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(float(C[2]),'night',True);bpy.app.driver_namespace['apply_selected_923']('night')
 primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True)
 for o in bpy.data.objects:
  if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*focal/w;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 bpy.context.view_layer.update();err=[]
 for xx,yy in [(-.14,-.11),(.14,.11),(.07,-.07),(-.07,.08),(0,0)]:
  wp=M@(Vector(C)+Matrix(R).transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*rw-(rw/2+xx*focal*rw/w),(1-v.y)*rh-(rh/2+yy*focal*rw/w)))
 assert max(err)<.15,err
 file=D/(key+'.png');s.render.filepath=str(file);pass_path(outs,D/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (D/(key+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'actual':True,'cameraWorldM':C.tolist(),'resolution':[rw,rh],'matchedPhoto':True,'cameraCalibrationErrorPx':max(err),'seconds':time.time()-t},indent=2));print('1187 actual',key,variant,flush=True)
