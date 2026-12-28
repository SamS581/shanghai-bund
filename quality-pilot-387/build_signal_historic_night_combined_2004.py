"""Licensed historical illumination projected only on actual modeled surfaces.
CC0 Hermann Luyken, 2014.
https://commons.wikimedia.org/wiki/File:2014.11.15.192034_HSBC_Building_Customs_House_Bund_night_Shanghai.jpg
Source pose approximate, masks omit dials and unrelated pixels; no background."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(strength=.76):
 D=json.loads((R/'heritage-night-public-references/hsbc-customs-combined-fit-private.json').read_text());C=np.asarray(D['position']);Q=np.asarray(D['frame']);f=float(D['parameters'][3]);w,h=D['sourceResolution']
 images={k:bpy.data.images.load(str(R/f'heritage-night-public-references/hsbc-customs-{k}-night-appearance.png'),check_existing=True)for k in ('dome','clock')}
 for im in images.values():im.pack()
 copies={};counts={}
 for o in bpy.context.scene.objects:
  if o.type!='MESH' or o.hide_render: continue
  name=o.name
  if name.startswith('landmark 178407325 part 623') and ('dome cap' in name or 'lantern projecting canopy' in name or 'lantern column' in name or 'lower stone sill' in name):kind='dome'
  elif name.startswith('landmark 178407318 part 617') and ('shaft' in name or 'clock' in name or 'base moulded' in name) and not 'luminous dial' in name:kind='clock'
  else:continue
  for slot in o.material_slots:
   old=slot.material
   if not old or not old.use_nodes:continue
   key=(kind,old.name)
   if key not in copies:
    m=old.copy();m.name='2004 heritage CC0 projected light '+kind+' '+old.name;N,L=m.node_tree.nodes,m.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_MATERIAL' and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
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
    em=N.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.35;L.new(tex.outputs['Color'],em.inputs['Color']);mix=N.new('ShaderNodeMixShader');L.new(fac,mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);copies[key]=m
   slot.link='OBJECT';slot.material=copies[key];counts[kind]=counts.get(kind,0)+1
 return dict(materialSlots=counts,materials=len(copies),limits='Projected 2014 CC0 appearance on modeled surfaces, approximate calibrated pose, bounded mask and view-facing normals, existing dials retained; date and exact light not guaranteed.')
