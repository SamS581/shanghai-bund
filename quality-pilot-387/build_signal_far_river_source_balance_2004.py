"""Far-field dusk water appearance calibration from real source RGB/texture
statistics. Existing near-wave geometry, optical IOR, near material and
water bounds remain intact. No exact wave-phase or radiometric claim."""
import bpy
def apply(variant='color'):
 assert variant in ('color','anisotropic','satin','soft-satin')
 m=bpy.data.materials['1689 physical Huangpu satin-ripple'];nt=m.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');camera=N.new('ShaderNodeCameraData');camera.label='Far reflection unresolved screen footprint';ramp=N.new('ShaderNodeMapRange');ramp.clamp=True;ramp.interpolation_type='SMOOTHERSTEP';ramp.inputs['From Min'].default_value=75.;ramp.inputs['From Max'].default_value=220.;ramp.inputs['To Min'].default_value=0.;ramp.inputs['To Max'].default_value=1.;L.new(camera.outputs['View Distance'],ramp.inputs['Value'])
 fac=ramp.outputs['Result'];em=p.inputs['Emission Color'];oldcolor=tuple(em.default_value);mix=N.new('ShaderNodeMixRGB');mix.blend_type='MIX';L.new(fac,mix.inputs['Fac'])
 if em.is_linked:L.new(em.links[0].from_socket,mix.inputs[1])
 else:mix.inputs[1].default_value=oldcolor
 # Actual distant water is dimmer and closer to neutral gray than prior warm
 # dusk environment approximation. Preserve near field through smooth ramp.
 mix.inputs[2].default_value=(.35,.39,.42,1.);L.new(mix.outputs['Color'],em)
 st=p.inputs['Emission Strength'];mul=N.new('ShaderNodeMath');mul.operation='MULTIPLY'
 if st.is_linked:L.new(st.links[0].from_socket,mul.inputs[0])
 else:mul.inputs[0].default_value=st.default_value
 ff=N.new('ShaderNodeMath');ff.operation='MULTIPLY_ADD';L.new(fac,ff.inputs[0]);ff.inputs[1].default_value=-.20;ff.inputs[2].default_value=1.;L.new(ff.outputs[0],mul.inputs[1]);L.new(mul.outputs[0],st)
 rough=p.inputs['Roughness'];orig=float(rough.default_value);rr=N.new('ShaderNodeMath');rr.operation='MULTIPLY_ADD';L.new(fac,rr.inputs[0]);rr.inputs[1].default_value=(.35 if variant=='satin' else .26 if variant=='soft-satin' else .20)-orig;rr.inputs[2].default_value=orig;L.new(rr.outputs[0],rough)
 out=dict(variant=variant,originalEmissionColor=oldcolor,farEmissionColor=[.35,.39,.42],originalRoughness=orig,farRoughness=.35 if variant=='satin' else .26 if variant=='soft-satin' else .20,farEmissionStrengthScale=.80,limits='Smooth unresolved far-view material calibration, retain near field and water geometry.')
 if variant=='anisotropic':
  # Far field: suppress excessive isotropic high-frequency bump noise and add
  # elongated reflection microtexture, keeping original normal at near range.
  normal=p.inputs['Normal'];assert normal.is_linked;old=normal.links[0].from_socket
  geo=N.new('ShaderNodeNewGeometry');vec=N.new('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.inputs[1].default_value=(.35,1.8,.2);L.new(geo.outputs['Position'],vec.inputs[0]);noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=.9;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.45;L.new(vec.outputs['Vector'],noise.inputs['Vector']);bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.20;bump.inputs['Distance'].default_value=.06;L.new(noise.outputs['Fac'],bump.inputs['Height'])
  a=N.new('ShaderNodeVectorMath');a.operation='SCALE';L.new(old,a.inputs[0]);inv=N.new('ShaderNodeMath');inv.operation='SUBTRACT';inv.inputs[0].default_value=1.;L.new(fac,inv.inputs[1]);L.new(inv.outputs[0],a.inputs['Scale'])
  b=N.new('ShaderNodeVectorMath');b.operation='SCALE';L.new(bump.outputs['Normal'],b.inputs[0]);L.new(fac,b.inputs['Scale']);add=N.new('ShaderNodeVectorMath');add.operation='ADD';L.new(a.outputs['Vector'],add.inputs[0]);L.new(b.outputs['Vector'],add.inputs[1]);norm=N.new('ShaderNodeVectorMath');norm.operation='NORMALIZE';L.new(add.outputs['Vector'],norm.inputs[0]);L.new(norm.outputs['Vector'],normal);out['farNormal']='elongated world-space procedural wave normal, no phase claim'
 return out
