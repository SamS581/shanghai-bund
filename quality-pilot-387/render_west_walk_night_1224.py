"""Actual walking-eye night comparison at two translated safe positions.
Use fixed world landmark look target, physically lit geometry, no reference
photo overlay in viewer-space; no claim of matched walking holdout."""
import bpy,numpy as np,math,time,json,os,sys
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';d=p/'west-walk-night-1224-actual';d.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
variant=os.getenv('BUND_ALT_VARIANT','base');keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=int(os.getenv('BUND_WALK_SAMPLES','32'));s.cycles.adaptive_threshold=.035;s.render.resolution_x=1024;s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 z,lat={'west-center':(145.,.8),'west-translated':(171.,-1.6)}[key];lo=float(np.interp(z,E[:,0],E[:,2]));hi=float(np.interp(z,E[:,0],E[:,3]));assert lo<=lat<=hi
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);T=np.array([-55.,23.,149.]);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]))
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(z,'night',True);bpy.app.driver_namespace['apply_selected_923']('night')
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*np.tan(np.deg2rad(82/2)));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 bpy.context.view_layer.update();file=d/(key+'-'+variant+'.png');s.render.filepath=str(file);pass_path(outs,d/(key+'-'+variant));t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (d/(key+'-'+variant+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'actual':True,'verifiedSafeEnvelope':True,'cameraWorldM':C.tolist(),'targetWorldM':T.tolist(),'samples':s.cycles.samples,'seconds':time.time()-t,'limits':'Actual 1.65 m walking eye, independent translation; no source image matched at this position, no final realism claim.'},indent=2));print('1224',key,variant,flush=True)
