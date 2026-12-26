"""Actual same safe walking camera, night only. Compare LED disabled/
enabled at one translated eye position pointed down toward ripples along
the river-side edge. No matched photograph or walkability expansion."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';d=p/'floodwall-night-1196/actual-walk';d.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rail=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')))
z=110.;safe=np.interp(z,E[:,0],E[:,3]);lat=float(safe-.35);assert np.interp(z,E[:,0],E[:,2])<=lat<=safe
x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);target=np.array([np.interp(z,rail[:,0],rail[:,1])+13.,-3.,z-8]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for variant in ('base','led'):
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(z,'night',True);bpy.app.driver_namespace['apply_selected_923']('night')
 for ma in bpy.data.materials:
  if ma.use_nodes and '1198 night floodwall activation' in ma.node_tree.nodes:ma.node_tree.nodes['1198 night floodwall activation'].outputs[0].default_value=float(variant=='led')
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*np.tan(np.deg2rad(78/2)));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 bpy.context.view_layer.update();file=d/(variant+'.png');s.render.filepath=str(file);pass_path(outs,d/variant);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (d/(variant+'-report.json')).write_text(json.dumps({'variant':variant,'actual':True,'verifiedSafeEnvelope':True,'cameraWorldM':C.tolist(),'targetWorldM':target.tolist(),'seconds':time.time()-t,'limits':'Actual walking eye at conservative route edge, not a matched reference; same physical geometry with only LED mode changed.'},indent=2));print('1198 walk',variant,flush=True)
