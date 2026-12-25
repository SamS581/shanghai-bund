"""Actual same-camera A/B dusk renders of three frozen whole photo views
spanning route and two headings. Matched sky source uses independent
semantic mask; source colors never read by renderer."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'))
p=Path.cwd()/'quality-pilot-387';qa=p/'route-sky-768-actual';qa.mkdir(exist_ok=True)
# Exact existing frozen calibrations (two opposing headings).
cases=[]
q=json.load(open(p/'north-architecture-581-actual/cases-private.json'))['cases'][0];cases.append({'key':'northwest','id':q['sourceID'],'C':q['cameraWorldM'],'R':q['rotationWorldToCamera'],'fov':q['fov']})
q=json.load(open(p/'white-facade-holdouts-716/cases-private.json'))[1];cases.append({'key':'centralwest','id':q['sourceId'],'C':q['cameraWorldM'],'R':q['rotationWorldToCamera'],'fov':q['fov']})
Q=json.load(open(p/'skyline-holdouts-506/cases-private.json'))
for label,key in [('229.18-holdout','southeast'),('-40.70-holdout','centraleast')]:
 q=next(r for r in Q if r['label']==label);cases.append({'key':key,'id':q['id'],'C':q['C'],'R':q['RworldToCamera'],'fov':2*math.degrees(math.atan(q['size']/(2*q['focalPx'])))})
(qa/'cases-private.json').write_text(json.dumps(cases,indent=2))
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();report=[]
for q in cases:
 if args and q['key'] not in args:continue
 for variant in ['baseline','smooth766']:
  mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
  for o in bpy.data.objects:
   if o.name.startswith('crowd CC0'):o.hide_render=True
  cam=s.camera;C=Vector(q['C']);R=Matrix(q['R']);cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
  setup=set_route_sky_766(float(C.z),'dusk',variant=='smooth766');bpy.context.view_layer.update()
  d=qa/variant;d.mkdir(exist_ok=True);file=d/(q['key']+'.png');s.render.filepath=str(file);pass_path(outnodes,d/q['key']);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  report.append({'case':q['key'],'variant':variant,'actual':True,'mode':'dusk','station':float(C.z),'setup':setup,'seconds':time.time()-t});(qa/'report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
