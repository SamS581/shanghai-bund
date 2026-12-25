"""Render equal eye-height views of the integrated north/south scene.
All views use same fixed geometry and camera orientation; no photographic
billboarding or novel-view image synthesis. Private render outputs only."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_468.py').read_text(),'optional_physical_mode','exec'))
arg=sys.argv[sys.argv.index('--')+1:];variant=arg[0];indices=[int(x) for x in arg[1:]]
Q=[(100.,'south','dusk',0.),(-175.,'south','dusk',0.),(229.18,'north','dusk',0.),(100.,'south','dusk',-2.),(100.,'south','day',0.),(100.,'south','night',0.),(229.18,'north','night',0.),(100.,'east','night',0.)]
qa=p/'integrated-city-468'/variant;qa.mkdir(parents=True,exist_ok=True)
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.03;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for i in indices:
 z,head,mode,offset=Q[i];mode_setup(mode);apply_optional_mode(mode,enable_near=False,enable_day_ground=False);x=float(np.interp(z,zv,xv))+offset;P=[x,gy(x,z)+1.65,z];q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector(P);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
 name=f'{i:02d}-{z:g}-{head}-{mode}';f=qa/(name+'.png');s.render.filepath=str(f);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000;report.append({'case':name,'mode':mode,'lateralM':offset,'seconds':time.time()-t,'actualRender':True,'resolution':[512,512]});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
