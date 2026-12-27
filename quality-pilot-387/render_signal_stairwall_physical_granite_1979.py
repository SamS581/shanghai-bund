"""Apply observed-stone-derived lighting-neutral grain and measured stone
courses to currently plain wall faces. Keep exact CP963 geometry and actual
photographic front wall/fixtures. This is inferred material continuation."""
import bpy,numpy as np,json,time,sys,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=np.load(O/'stairwell-local-platform-private.npz');c=D['origin'];axis=D['along'];norm=D['normal'];fit=D['fit'];s=bpy.context.scene;cam=s.camera
E=json.load(open(O/'stairwall-physical-stone-evidence-public.json'));course=E['upperCourseSpacingM'];width=E['strongVerticalMedianSpacingM']
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(u,v,h):
 p=c+axis*u+norm*v;p[1]=h;return p
def g(u,v):return fit[0]+fit[1]*u+fit[2]*v
def make(key,old):
 m=old.copy();m.name='1979 physically shaded actual-grain inferred '+key;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
 pos=n.new('ShaderNodeNewGeometry');xyz0=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],xyz0.inputs[0]);z=xyz0.outputs['Z']
 def math(op,a,b=None):
  q=n.new('ShaderNodeMath');q.operation=op
  for j,v in enumerate([a,b]):
   if v is None:continue
   if hasattr(v,'node'):L.new(v,q.inputs[j])
   else:q.inputs[j].default_value=float(v)
  return q.outputs[0]
 def dot(inp,vec):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';L.new(inp,q.inputs[0]);q.inputs[1].default_value=w(vec);return q.outputs['Value']
 rel=n.new('ShaderNodeVectorMath');rel.operation='SUBTRACT';L.new(pos.outputs['Position'],rel.inputs[0]);rel.inputs[1].default_value=w(c)
 u=dot(rel.outputs['Vector'],axis);v=dot(rel.outputs['Vector'],norm);nn=math('ABSOLUTE',dot(pos.outputs['Normal'],axis));choose=math('GREATER_THAN',nn,.707)
 hu=math('ADD',math('MULTIPLY',u,math('SUBTRACT',1,choose)),math('MULTIPLY',v,choose))
 # World scale periodic actual grain. Physical stone courses use measured
 # joint spacing, with inferred half-offset on alternating courses.
 hu0=math('MULTIPLY',hu,1.0/.85);z0=math('MULTIPLY',z,1.0/.85);uv=n.new('ShaderNodeCombineXYZ');L.new(hu0,uv.inputs['X']);L.new(z0,uv.inputs['Y'])
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/f'stairwall-{key}-inferred-physical-granite-private.png'));L.new(uv.outputs[0],t.inputs['Vector']);t.extension='REPEAT'
 h=n.new('ShaderNodeTexImage');h.image=bpy.data.images.load(str(O/f'stairwall-{key}-inferred-physical-granite-height-private.png'));h.image.colorspace_settings.name='Non-Color';L.new(uv.outputs[0],h.inputs['Vector']);h.extension='REPEAT'
 zrel=math('SUBTRACT',float(fit[0]),z);row=math('FLOOR',math('DIVIDE',zrel,course));alt=math('MULTIPLY',math('MODULO',row,2),.5)
 # Use 1.52 m strong actual vertical spacing and 0.586 m course.
 su=math('FRACT',math('ADD',math('DIVIDE',hu,width),alt));sv=math('FRACT',math('DIVIDE',zrel,course))
 du=math('MULTIPLY',math('MINIMUM',su,math('SUBTRACT',1,su)),width);dv=math('MULTIPLY',math('MINIMUM',sv,math('SUBTRACT',1,sv)),course);dist=math('MINIMUM',du,dv)
 # Smooth 5–10 mm joint, no seams on horizontal coping; slope threshold.
 sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Normal'],sep.inputs[0]);vertical=math('LESS_THAN',math('ABSOLUTE',sep.outputs['Z']),.4);joint=math('MULTIPLY',vertical,math('MINIMUM',1,math('MAXIMUM',0,math('DIVIDE',math('SUBTRACT',.010,dist),.006))))
 mx=n.new('ShaderNodeMixRGB');mx.blend_type='MIX';L.new(joint,mx.inputs[0]);L.new(t.outputs['Color'],mx.inputs[1]);mx.inputs[2].default_value=(.18,.19,.18,1) if key=='upper' else (.11,.12,.12,1)
 bs=n.new('ShaderNodeBsdfPrincipled');L.new(mx.outputs[0],bs.inputs['Base Color']);bs.inputs['Metallic'].default_value=0;bs.inputs['Roughness'].default_value=.83
 b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.22;b.inputs['Distance'].default_value=.009;L.new(h.outputs['Color'],b.inputs['Height'])
 b2=n.new('ShaderNodeBump');b2.inputs['Strength'].default_value=.42;b2.inputs['Distance'].default_value=.007;L.new(math('SUBTRACT',1,joint),b2.inputs['Height']);L.new(b.outputs[0],b2.inputs['Normal']);L.new(b2.outputs[0],bs.inputs['Normal'])
 out=n.new('ShaderNodeOutputMaterial');L.new(bs.outputs[0],out.inputs['Surface']);return m
rec=[]
for name,ids in [('1742 source-constrained long recessed stair and guard',[(3,'upper'),(4,'lower')]),('1703 source-bounded stair and connected landing',[(1,'upper')])]:
 ob=bpy.data.objects[name]
 for i,key in ids:
  old=ob.material_slots[i].material;rec.append((ob,i,old,make(key,old)))
# Dusk actual measured front material index 10 and prior independently
# located signs/vents untouched. Only local unseen wall materials changed.
assert bpy.data.objects['1742 source-constrained long recessed stair and guard'].material_slots[10].material.name.startswith('1969')
def choose(on):
 for ob,i,old,new in rec:ob.material_slots[i].material=new if on else old
 bpy.context.view_layer.update()
origin=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=27
rep={'limits':'Existing CP963 geometry exact and directly observed front wall/fixtures preserved. Inferred other wall faces with actual source grain and measured joint courses. Actual viewpoints only; no separate source photo of all unseen wall faces.','views':[],'materials':[(o.name,i,old.name,new.name)for o,i,old,new in rec]}
for k,(u,v,low) in enumerate([(-1.55,1.4,False),(.85,1.4,False),(-1.7,-2.35,True)]):
 h=-6.142 if low else g(u,v)+.012;C=xyz(u,v,h+1.65);direction=(axis*.85+norm*.35) if low else (-norm*.55+axis*.83);direction[1]=.06 if low else -.20
 cam.location=w(C);cam.rotation_euler=w(direction).to_track_quat('-Z','Y').to_euler()
 for on in (False,True):
  choose(on);label='stone'if on else'prior';s.render.filepath=str(O/f'stairwall-physical-walk{k}-{label}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'index':k,'variant':label,'eyeHeightM':1.65,'seconds':time.time()-t})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=origin
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
choose(True)
(O/'stairwall-physical-walk-render-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-stairwell-physical-stone-1979-trial.blend'))
