"""Actual translated day/night comparisons on one integrated physical
architecture scene. Standard exposure, native physical lighting; no
fictional matched daylight photo. Uses two of previous fixed walk cameras
for continuity with verified baseline images."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';s0=(p/'render_route_radiance_527.py').read_text();exec(compile(s0.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
variant=sys.argv[sys.argv.index('--')+1];qa=p/'architecture-modes-645-actual'/variant;qa.mkdir(parents=True,exist_ok=True);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);baseCrowd={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith('crowd CC0')};cases=[]
for z,lat,target,mode in [(145,-1.2,[-56,29,150],'day'),(220,1.2,[-56,30,156],'day'),(145,-1.2,[-56,29,150],'night')]:
 x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array(target)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));cases.append((f'eye-{z}-{mode}',C,R,78,mode))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.045;s.render.resolution_percentage=100;s.render.resolution_x=s.render.resolution_y=640
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();rows=[]
for name,C,R,FOV,mode in cases:
 mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
 for o in bpy.data.objects:
  if o.name in baseCrowd:o.hide_render=baseCrowd[o.name]
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@Matrix(R).transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(FOV)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.;bpy.context.view_layer.update()
 file=qa/(name+'.png');s.render.filepath=str(file);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 rows.append(dict(case=name,mode=mode,actual=True,seconds=time.time()-t,resolution=640,limits='Actual translated render; no matched independent day/night eye-height photograph.'));(qa/'report.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
