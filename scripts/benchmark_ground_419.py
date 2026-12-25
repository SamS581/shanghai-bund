"""Independent entire photographic holdouts at previously frozen cameras.
Only ground texture weighting changes within a shared physical scene.
Actual Cycles renders; no reference image drives material tuning."""
import bpy,json,sys,numpy as np,time,math
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';qa=p/'ground-qa-419'
# Use same lighting benchmark, no other geometry/texture changes.
src=(p/'render_benchmark.py').read_text();prefix=src.split('scene.render.use_persistent_data=True')[0];exec(compile(prefix,'benchmark_shared','exec'))
lighting('dusk')
for o in bpy.data.objects:
 if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city','synthetic visitor')):o.hide_render=True
 if o.name.startswith(('clipped geographic longitudinal','measured gap surface')):o.hide_render=False
# Explicit photographic-alpha multipliers only, not authored geometry/roughness/normal.
weights=[]
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 mat=o.data.materials[0];n=mat.node_tree.nodes
 for u in n:
  if u.type!='UVMAP' or u.uv_map not in ('UVMap','MeasuredGrainUV'):continue
  for link in u.outputs[0].links:
   tex=link.to_node
   if tex.type!='TEX_IMAGE':continue
   for al in tex.outputs['Alpha'].links:
    mult=al.to_node
    if mult.type=='MATH' and mult.operation=='MULTIPLY':weights.append((mult,float(mult.inputs[1].default_value)))
assert len(weights)>=13,len(weights)
# First independent image from 08 and 09; complete holdouts not seen in texture training.
cases=[]
for t in ['08','09']:cases.append(json.load(open(qa/(t+'-cases.json')))[0])
arg=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if arg:cases=[cases[int(a)] for a in arg]
s=bpy.context.scene;s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.02;s.render.resolution_x=s.render.resolution_y=384;s.render.resolution_percentage=100
R0=Matrix(((1,0,0),(0,0,-1),(0,1,0)));report=[]
for case in cases:
 q=case['view'];P=Vector(q['cameraWorldM']);R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=R0@P;cam.rotation_euler=(R0@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(case['fov'])/2));cam.data.clip_end=5000
 for mode in ['baseline','candidate']:
  for node,w in weights:node.inputs[1].default_value=w if mode=='candidate' else 0.
  name=f"{case['label']}-{mode}.png";s.render.filepath=str(qa/name);start=time.time();bpy.ops.render.render(write_still=True);report.append({'case':case['label'],'variant':mode,'seconds':time.time()-start,'textureWeights':len(weights),'actualRender':True});(qa/'render-report.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
