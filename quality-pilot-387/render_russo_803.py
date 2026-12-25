"""Actual separately heldout Russo front crops. Choose baseline or physical
candidate via script arguments and prepared scene; source reference never
read by renderer. Same camera, sky, and sampling."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'))
qa=p/'russo-797-actual';cases=json.load(open(qa/'cases-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];kind=args[0];assert kind in ('baseline','russo796','russo803');s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for q in cases:
 if len(args)>1 and q['key'] not in args[1:]:continue
 mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
 for o in bpy.data.objects:
  if o.name.startswith('crowd CC0'):o.hide_render=True
 cam=s.camera;C=Vector(q['cameraWorldM']);R=Matrix(q['rotationWorldToCamera']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 setup=set_route_sky_766(float(C.z),'dusk',True);bpy.context.view_layer.update();d=qa/kind;d.mkdir(exist_ok=True);file=d/(q['key']+'.png');s.render.filepath=str(file);pass_path(outnodes,d/q['key']);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 report.append({'case':q['key'],'variant':kind,'actual':True,'station':float(C.z),'setup':setup,'seconds':time.time()-t});(qa/(kind+'-report.json')).write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
