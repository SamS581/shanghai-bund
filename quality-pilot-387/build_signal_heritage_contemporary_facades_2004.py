"""Licensed historical illumination projected only on actual modeled surfaces.
CC0 DvTor8303, April 2026.
https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(1).jpg
Source pose approximate, masks omit dials and unrelated pixels; no background."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(strength=.68,fallback=0.):
 D=json.loads((R/'heritage-night-public-references/hsbc-customs-contemporary-fit-private.json').read_text());C=np.asarray(D['position']);Q=np.asarray(D['frame']);f=float(D['parameters'][3]);w,h=D['sourceResolution']
 visibility=json.loads((R/'heritage-night-public-references/heritage-2026-facades-visibility-private.json').read_text());images={k:bpy.data.images.load(str(R/f'heritage-night-public-references/heritage-2026-{k}-facade-appearance.png'),check_existing=True)for k in ('hsbc','customs')}
 for im in images.values():im.pack()
 copies={};counts={}
 for o in bpy.context.scene.objects:
  if o.type!='MESH' or o.hide_render: continue
  name=o.name
  kind=next((k for k in ('hsbc','customs') if name in visibility[k]['objects']),None)
  if kind is None:continue
  for slot in o.material_slots:
   old=slot.material
   if not old or not old.use_nodes:continue
   key=(kind,old.name)
   if key not in copies:
    m=old.copy();m.name='2004 heritage 2026 CC0 facade light '+kind+' '+old.name;N,L=m.node_tree.nodes,m.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_MATERIAL' and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
    geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=tuple(C);L.new(geo.outputs['Position'],sub.inputs[0])
    def dot(vec):
     n=N.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';n.inputs[1].default_value=tuple(vec);L.new(sub.outputs['Vector'],n.inputs[0]);return n.outputs['Value']
    def mm(op,a,b):
     n=N.new('ShaderNodeMath');n.operation=op
     for i,v in enumerate((a,b)):
      if isinstance(v,(int,float)):n.inputs[i].default_value=v
      else:L.new(v,n.inputs[i])
     return n.outputs[0]
    x,y,z=[dot(Q[:,i])for i in range(3)];u=mm('ADD',mm('MULTIPLY',mm('DIVIDE',x,z),f/w),.5);v=mm('ADD',mm('MULTIPLY',mm('DIVIDE',y,z),f/h),.5)
    uv=N.new('ShaderNodeCombineXYZ');L.new(u,uv.inputs['X']);L.new(v,uv.inputs['Y'])
    tex=N.new('ShaderNodeTexImage');tex.image=images[kind];tex.extension='CLIP';L.new(uv.outputs[0],tex.inputs['Vector'])
    rev=N.new('ShaderNodeVectorMath');rev.operation='SCALE';rev.inputs['Scale'].default_value=-1;L.new(sub.outputs[0],rev.inputs[0]);normalize=N.new('ShaderNodeVectorMath');normalize.operation='NORMALIZE';L.new(rev.outputs[0],normalize.inputs[0]);facing=N.new('ShaderNodeVectorMath');facing.operation='DOT_PRODUCT';L.new(normalize.outputs[0],facing.inputs[0]);L.new(geo.outputs['Normal'],facing.inputs[1])
    ramp=N.new('ShaderNodeMapRange');ramp.clamp=True;ramp.inputs['From Min'].default_value=.15;ramp.inputs['From Max'].default_value=.65;L.new(facing.outputs['Value'],ramp.inputs['Value'])
    fac=mm('MULTIPLY',mm('MULTIPLY',tex.outputs['Alpha'],ramp.outputs[0]),strength)
    em=N.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.12
    # Retain underlying photographed albedo luminance variation where available.
    pbr=next((node for node in N if node.type=='BSDF_PRINCIPLED'),None)
    if pbr:
     b=pbr.inputs['Base Color'];gray=N.new('ShaderNodeRGBToBW')
     if b.is_linked:L.new(b.links[0].from_socket,gray.inputs[0])
     else:gray.inputs[0].default_value=tuple(b.default_value)
     scale=N.new('ShaderNodeMapRange');scale.clamp=True;scale.inputs['From Min'].default_value=.025;scale.inputs['From Max'].default_value=.58;scale.inputs['To Min'].default_value=.64;scale.inputs['To Max'].default_value=1.16;L.new(gray.outputs[0],scale.inputs['Value'])
     mul=N.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;L.new(tex.outputs['Color'],mul.inputs[1]);L.new(scale.outputs[0],mul.inputs[2]);L.new(mul.outputs[0],em.inputs['Color'])
    else:L.new(tex.outputs['Color'],em.inputs['Color'])
    if fallback>0:
     # Bounded inferred warm illumination of the same visible facade actors
     # using median actual contemporary source colors; not a measured texture
     # outside the visibility mask. Use original albedo variation where present.
     fb=N.new('ShaderNodeEmission');fb.inputs['Strength'].default_value=.82
     rgb=(.610,.258,.047,1.) if kind=='hsbc' else (.578,.227,.033,1.)
     if pbr:
      tint=N.new('ShaderNodeMixRGB');tint.blend_type='MULTIPLY';tint.inputs[0].default_value=1.;tint.inputs[1].default_value=rgb;L.new(scale.outputs[0],tint.inputs[2]);L.new(tint.outputs[0],fb.inputs['Color'])
     else:fb.inputs['Color'].default_value=rgb
     fbmix=N.new('ShaderNodeMixShader');L.new(mm('MULTIPLY',ramp.outputs[0],fallback),fbmix.inputs[0]);L.new(prior,fbmix.inputs[1]);L.new(fb.outputs[0],fbmix.inputs[2]);prior=fbmix.outputs[0]
    mix=N.new('ShaderNodeMixShader');L.new(fac,mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);copies[key]=m
   slot.link='OBJECT';slot.material=copies[key];counts[kind]=counts.get(kind,0)+1
 return dict(materialSlots=counts,materials=len(copies),inferredFallbackMix=fallback,limits='Projected 2026 CC0 appearance on modeled surfaces, approximate calibrated pose, bounded mask and view-facing normals, geometry/albedo detail preserved where possible; date and exact light not guaranteed.')
