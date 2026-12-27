"""Angularly bounded water appearance proxy. Preserve prior material outside measured
north-facing training directions; smooth mix of two surface shaders in world incoming ray.
No hard camera position switches. Geometry untouched. Prior and balanced shader values
match their independently rendered trials. No reserve-fit angular calibration."""
import bpy
def install(m):
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output')
 # Work either on CP937 original or already global balanced candidate. Restore exact prior.
 assert b.inputs['Emission Strength'].is_linked
 for lk in list(n['Bump.001'].inputs['Normal'].links):l.remove(lk)
 n['Math'].inputs[1].default_value=.255
 b.inputs['Emission Color'].default_value=(.60,.46,.36,1);b.inputs['Base Color'].default_value=(.027,.039,.046,1);b.inputs['Roughness'].default_value=.11
 n['1670 wind wave normal'].inputs['Strength'].default_value=.60;n['1670 capillary ripple normal'].inputs['Strength'].default_value=.65;n['Bump'].inputs['Strength'].default_value=.58
 def clone(old,name):
  q=n.new(old.bl_idname);q.name=name;q.label=name
  if old.type=='MATH':q.operation=old.operation;q.use_clamp=old.use_clamp
  if old.type=='BUMP':q.invert=old.invert
  for j,src in enumerate(old.inputs):
   dst=q.inputs[j]
   if hasattr(src,'default_value') and hasattr(dst,'default_value'):
    try:dst.default_value=src.default_value
    except (TypeError,ValueError):pass
   if src.is_linked:l.new(src.links[0].from_socket,dst)
  return q
 new=clone(b,'1953 balanced northern water BSDF')
 new.inputs['Emission Color'].default_value=(.47,.435,.414,1);new.inputs['Base Color'].default_value=(.045,.061,.065,1);new.inputs['Roughness'].default_value=.13
 emo=clone(n['Math'],'1953 neutral unresolved reflection scale');emo.inputs[1].default_value=.155;l.new(emo.outputs[0],new.inputs['Emission Strength'])
 n['1670 wind wave normal'].inputs['Strength'].default_value=.30;n['1670 capillary ripple normal'].inputs['Strength'].default_value=.40;n['Bump'].inputs['Strength'].default_value=.28
 # Those wind nodes remain unconnected to original shader; link cloned satin chain only.
 p=clone(n['Bump.001'],'1953 balanced satin broad normal');q=clone(n['Bump.002'],'1953 balanced satin fine normal');l.new(n['Bump'].outputs['Normal'],p.inputs['Normal']);l.new(p.outputs['Normal'],q.inputs['Normal']);l.new(q.outputs['Normal'],new.inputs['Normal'])
 # World north is +Blender Y. Geometry Incoming points back toward viewer.
 # Support boundary chosen from north-facing training view domain, not from a reserve image.
 g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Incoming'],sep.inputs[0]);neg=n.new('ShaderNodeMath');neg.operation='MULTIPLY';neg.inputs[1].default_value=-1;l.new(sep.outputs['Y'],neg.inputs[0]);weights=n.new('ShaderNodeMapRange');weights.name='1953 north training angular support';weights.interpolation_type='SMOOTHSTEP';weights.clamp=True;weights.inputs['From Min'].default_value=.80;weights.inputs['From Max'].default_value=.92;l.new(neg.outputs[0],weights.inputs['Value'])
 mix=n.new('ShaderNodeMixShader');mix.name='1953 angular water appearance';l.new(weights.outputs[0],mix.inputs[0]);l.new(b.outputs['BSDF'],mix.inputs[1]);l.new(new.outputs['BSDF'],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 return {'limits':'Smooth world-directional proxy bound to source-training north heading. Prior physical shader preserved outside angular support. Not an optical model or true wave simulation. No position-dependent switch.','northSupportDotRange':[.80,.92],'mixName':mix.name}
