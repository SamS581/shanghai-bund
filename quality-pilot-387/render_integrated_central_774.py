"""Actual physical central-zone integration: simulated seated/standing
visitors, physically reconstructed planting and architectural materials,
smooth dusk environment. West/east + translated eye-height day/night.
Dusk-facing-east uses prior source-depth/consensus river appearance
renderer. No heldout photo used. Offline high-quality WIP, not realtime."""
import bpy,json,numpy as np,math,sys,time
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'))
qa=p/'central-integrated-774-actual';qa.mkdir(exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);crowd={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith('crowd CC0')}
cases=[(45,1.,'west','dusk'),(45,1.,'west','day'),(45,1.,'west','night'),(77,-1.,'west','dusk'),(45,-.7,'east','dusk')]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[];args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
for z,lat,head,mode in cases:
 name=f'eye-{z}-{head}-{mode}'
 if args and name not in args:continue
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3])
 if head=='west':
  target=np.array([-57,12,44] if z==45 else [-53,12,68]);fw=target-np.array(C);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack((rr,dd,fw)));FOV=78
 else:
  q=refs['east'];R=Quaternion(q['quatWXYZ']).to_matrix();FOV=q['fov']
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 for nm,hidden in crowd.items():bpy.data.objects[nm].hide_render=hidden
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0;cam.data.clip_end=5000
 sky=set_route_sky_766(z,mode,True);proxy=None;restore=[]
 if mode=='dusk' and head=='east':
  ids,weights=select(C.z,smooth=True);proxy=new_proxy(ids,weights,virtualC=C);restore=cut_solid(ids);restore.append(water_sources(ids,weights,consensus=True))
 bpy.context.view_layer.update();file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 rows.append({'case':name,'actual':True,'stationM':z,'eyeHeightM':1.65,'lateralOffsetM':lat,'heading':head,'mode':mode,'sky':sky,'priorSourceDepthWater':bool(proxy),'seconds':time.time()-t,'resolution':640,'limits':'Actual translated scene, anonymous static simulated crowd and traffic; no matched independent eye-height photo. Source sky only dusk.'});(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
 if proxy:clear(proxy,restore)
