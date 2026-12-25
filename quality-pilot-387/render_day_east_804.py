"""Actual paired day comparison on same fixed scene. 2024 CC0 skyline
reference (never embedded, source-day calibration reserved landmarks);
two separate translated pedestrian eye-height positions. No evaluation
photo read by renderer. Candidate 801 uses other 2025 photograph only."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'));exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_modes','exec'));mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True)
exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day_proxy','exec'));state=install_day_proxy_804()
qa=p/'day-east-804-actual';qa.mkdir(exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);d=json.load(open(p/'commons-day-568/skyline-2024-1-daycalibration-private.json'));qK=np.array(d['K']);W,H=d['size']
# Prior holdout camera independent of new image. Correct sensor fit/crop.
cases=[{'name':'public2024','C':d['C'],'R':d['R'],'res':[800,600],'fov':math.degrees(2*math.atan(W/(2*qK[0,0]))),'ref':True}]
for z,lat in [(-155,1.0),(45,-1.)]:
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3])
 q=refs['east'];cases.append({'name':f'eye-{z:g}','C':list(C),'R':[list(x) for x in Quaternion(q['quatWXYZ']).to_matrix()],'res':[640,640],'fov':q['fov'],'ref':False})
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.045;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[];args=sys.argv[sys.argv.index('--')+1:]
for q in cases:
 if args and q['name'] not in args:continue
 for o in bpy.data.objects:
  if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 cam=s.camera;C=Vector(q['C']);R=Matrix(q['R']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 s.render.resolution_x,s.render.resolution_y=q['res']
 for variant in ['day804']:
  toggle_day_proxy_804(state,variant=='day804');bpy.context.view_layer.update();name=q['name']+'-'+variant;file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  rows.append({'case':q['name'],'variant':variant,'actual':True,'resolution':q['res'],'seconds':time.time()-t,'limits':'Fixed same physical scene and camera; candidate fixed-surface color transfer only. Reference date and lighting differ.'});(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
