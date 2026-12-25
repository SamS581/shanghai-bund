"""Render independent calibrated heldouts from the selected physical scene.
Only a reversible training-derived native paving color layer changes; same
geometry, lighting, camera, roughness, normal and fixed masks. Reference
photographs are not read during rendering. No claim of scan-complete geometry."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_river_scene_448.py').read_text()
exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_483.py').read_text(),'optional_physical_mode','exec'))
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
# Build the optional color layer; never use references in this step.
knobs=[]
for tile in ('tile-00','tile-01'):
 d=Path.cwd()/('corridor-paving-487-'+tile);r=json.load(open(d/'report.json'));o=bpy.data.objects['photographic paving band '+tile]
 ma=o.data.materials[0];n=ma.node_tree.nodes;l=ma.node_tree.links
 bs=n.get('Principled BSDF');mx=n.get('Daylight physical material toggle 456');gain=n.get('Physical daytime diffuse gain 456')
 target=mx.inputs[1] if mx else bs.inputs['Base Color'];old=target.links[0].from_socket;x0,z0,x1,z1=r['boundsXZ'];u=o.data.uv_layers.new(name='Native corridor UV 489')
 for li in o.data.loops:
  x,y,z=o.data.vertices[li.vertex_index].co;u.data[li.index].uv=((x-x0)/(x1-x0),1-(-y-z0)/(z1-z0))
 uv=n.new('ShaderNodeUVMap');uv.uv_map=u.name;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/'paving-15mm-consensus.png'));t.extension='CLIP';t.image.pack();l.new(uv.outputs[0],t.inputs['Vector'])
 scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=1.12;l.new(t.outputs['Color'],scale.inputs[0])
 w=n.new('ShaderNodeMath');w.name='Native corridor 489 weight';w.operation='MULTIPLY';l.new(t.outputs['Alpha'],w.inputs[0]);knobs.append(w)
 mix=n.new('ShaderNodeMixRGB');mix.name='Native measured corridor 489';l.new(w.outputs[0],mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(scale.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],target)
 if gain:l.new(mix.outputs[0],gain.inputs[0])
rows=sum([json.load(open(Path('corridor-paving-487-'+tile)/'cases.json')) for tile in ('tile-00','tile-01')],[])
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.035;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100
report=[];qa=p/'native-corridor-489-actual';qa.mkdir(exist_ok=True)
for q in rows:
 v=q['view'];C=Vector(v['cameraWorldM']);R=Quaternion(v['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
 for variant,weight in [('baseline',0),('candidate',.72)]:
  for w in knobs:w.inputs[1].default_value=weight
  f=qa/(q['label']+'-'+variant+'.png');s.render.filepath=str(f);t0=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
  r={'case':q['label'],'variant':variant,'actual':True,'seconds':time.time()-t0,'resolution':[384,384],'mixWeight':weight};report.append(r);(qa/'report.json').write_text(json.dumps(report,indent=2));print(r,flush=True)
