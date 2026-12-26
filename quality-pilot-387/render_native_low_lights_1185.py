"""Matched native source-camera true render, frozen reserve photographs.
No eye-height realism asserted by source-camera comparison alone."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-native-low-lights-1185-actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
V={q['name']:q for q in json.load(open(p/'north-context-1016/views-1016-private.json')) if q['role']=='holdout'};variant=os.environ.get('BUND_ARCH_VARIANT','base');keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for k in keys:
 q=V[k];C=np.array(q['C']);R=Matrix(q['R']);H,W=q['shape'];s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100
 mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(float(C[2]),'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*q['F']/W;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 f=d/(k+'-'+variant+'.png');s.render.filepath=str(f);pass_path(outs,d/(k+'-'+variant));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
 (d/(k+'-'+variant+'-report.json')).write_text(json.dumps({'case':k,'variant':variant,'cameraWorldM':C.tolist(),'actual':True,'resolution':[W,H],'seconds':time.time()-t,'limits':'Full photo held out of shape and color fitting, fixed calibrated native perspective.'},indent=2))
