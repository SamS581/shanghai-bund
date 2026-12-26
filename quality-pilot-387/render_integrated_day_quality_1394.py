"""Actual continuous-world physical scene checkpoints, variable headings
and day/dusk/night at independently selected on-route walking positions.
No source-camera pose used and no matched reference is asserted.
"""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
qa=p/os.environ.get('BUND_RENDER_OUTPUT','integrated-day-1394-actual');qa.mkdir(exist_ok=True)
rx=int(os.environ.get('BUND_RENDER_W','640'));ry=int(os.environ.get('BUND_RENDER_H','640'));samples=int(os.environ.get('BUND_RENDER_SAMPLES','18'));assert 320<=rx<=1920 and 320<=ry<=1080 and 8<=samples<=64
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
cases=[
 ('plaza-day-north',112,-1.1,'north','day',[7,0,-40]),
 ('plaza-day-south',112,1.3,'south','day',[54,0,260]),
 ('plaza-day-east',118,.6,'east','day',[900,160,-100]),
 ('plaza-day-west',101,-1.5,'west','day',[-40,15,100]),
 ('north-end-day',-163,.8,'north','day',[-5,1,-220]),
 ('south-end-night',215,.2,'south','night',[70,3,290])]

args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=samples;s.cycles.adaptive_threshold=.042 if rx==640 else .035;s.render.resolution_x=rx;s.render.resolution_y=ry;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for key,z,lat,head,mode,target in cases:
 if args and key not in args:continue
 assert E[0,0]<=z<=E[-1,0] and np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3])
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z])
 if target is None:
  q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix();fov=q['fov']
 else:
  fw=np.array(target)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));fov=78
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,mode=='day');sky=set_route_sky_766(z,mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
 if mode=='night' and head=='west':
  primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True);sky={'mode':'night','sourceWestHaze786':True}
 
 # Explicit optional anonymized scan crowd; actual static source tests elsewhere.
 crowd=os.getenv('BUND_REVIEW_CROWD','1')=='1'
 for ob in bpy.data.objects:
  if ob.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor')) and ob.instance_collection and not crowd:ob.hide_render=True
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(fov)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 activity=bpy.app.driver_namespace.get('activity_lod_1446');nearLOD=activity(cam.location,True) if activity else 0
 bpy.context.view_layer.update();file=qa/(key+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 report.append({'case':key,'actual':True,'cameraWorldM':C.tolist(),'verifiedEnvelope':True,'mode':mode,'heading':head,'sky':sky,'nativeDaySolidTransfer':mode=='day','seconds':time.time()-t,'resolution':[rx,ry],'samples':samples,'optionalAnonymousCrowd':crowd,'activityNearLODInstances':nearLOD,'limits':'Integrated physical WIP; anonymous simulated activity and inferred PBR surfaces, fixed geometry with source-conditioned city textures. No matched photo at this eye height. No playable runtime or photoreal claim.'});(qa/f'{key}-report.json').write_text(json.dumps(report[-1],indent=2));(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
