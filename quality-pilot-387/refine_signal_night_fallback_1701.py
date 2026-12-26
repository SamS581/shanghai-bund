"""Screen broad, dim, source-shaped radiance for unsupported nighttime skyline
facades, not a new measured illumination program. Actual source-projection
nodes untouched. Reduce synthetic high-frequency fallback window glare.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-native-night-1695';O=J/'signal-night-coherent-fallback-1701';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
base={};variant={};count=[]
def mathf(n,l,op,a,b):
 x=n.new('ShaderNodeMath');x.operation=op
 for i,v in enumerate((a,b)):
  if hasattr(v,'bl_idname'):l.new(v,x.inputs[i])
  else:x.inputs[i].default_value=v
 return x.outputs[0]
def scale(n,l,color,amount):
 x=n.new('ShaderNodeVectorMath');x.operation='SCALE'
 if hasattr(color,'bl_idname'):l.new(color,x.inputs[0])
 else:x.inputs[0].default_value=color[:3]
 if hasattr(amount,'bl_idname'):l.new(amount,x.inputs['Scale'])
 else:x.inputs['Scale'].default_value=amount
 return x.outputs[0]
for m in list(bpy.data.materials):
 if not m.use_nodes or not m.name.startswith('1695 actual night 1672 projected'):continue
 new=m.copy();new.name='1701 coherent unsupported '+m.name;n=new.node_tree.nodes;l=new.node_tree.links;num=0
 # Adjust only the physical fallback Principled nodes, never source photo Emission.
 for b in list(n):
  if b.bl_idname!='ShaderNodeBsdfPrincipled' or 'pearl' in m.name.lower():continue
  col=b.inputs['Base Color'].links[0].from_socket if b.inputs['Base Color'].is_linked else tuple(b.inputs['Base Color'].default_value)
  ec=b.inputs['Emission Color'].links[0].from_socket if b.inputs['Emission Color'].is_linked else tuple(b.inputs['Emission Color'].default_value)
  st=b.inputs['Emission Strength'].links[0].from_socket if b.inputs['Emission Strength'].is_linked else float(b.inputs['Emission Strength'].default_value)
  for key in ('Emission Color','Emission Strength'):
   for q in list(b.inputs[key].links):l.remove(q)
  diffuse=scale(n,l,col,.15);windows=scale(n,l,ec,mathf(n,l,'MULTIPLY',st,.18));add=n.new('ShaderNodeVectorMath');add.operation='ADD';l.new(diffuse,add.inputs[0]);l.new(windows,add.inputs[1]);l.new(add.outputs[0],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=1.;num+=1
 if num:base[m.name]=m;variant[m.name]=new;count.append({'material':m.name,'fallbackNodes':num})
slots=[]
for o in s.objects:
 if o.type!='MESH':continue
 for i,slot in enumerate(o.material_slots):
  m=slot.material
  if m and m.name in variant:slots.append((o,i,m,variant[m.name]))
def apply(v):
 for o,i,m,new in slots:o.material_slots[i].material=new if v else m
rep={'modifiedFallbackMaterials':count,'slotCount':len(slots),'limits':'Dusk-derived base color at 0.15 relative strength and existing sparse window source at 0.18; inferred dim coherent radiance only where actual night sources have no support. Exact night source-radiance shader untouched. Separate selection after held-out checks.'}
apply(True);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-native-night-coherent-1701.blend'))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=True
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):ob.hide_render=True
cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
def view(q):
 W,H=q['W'],q['H'];z=640/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
def walking(c,fw):
 def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
 cam.location=w(c);cam.rotation_euler=(w(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=720;s.render.resolution_y=480
rep['actualViews']=[]
def render(label,k):
 apply(k);s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'view':label,'candidate':k,'seconds':time.time()-t});(O/'coherent-night-fallback-public.json').write_text(json.dumps(rep,indent=2))
d=json.load(open(A/'night-current-depth-private.json'));rows={q['name']:q for q in d['rows']}
for nm in d['reserve']:
 view(rows[nm]);render(nm+'-baseline-preview',False);render(nm+'-coherent-preview',True)
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c
walking(c,fw);render('walk-baseline-preview',False);render('walk-coherent-preview',True);walking(c+[-.45,0,-4.],fw);render('walk-translated-coherent-preview',True)
