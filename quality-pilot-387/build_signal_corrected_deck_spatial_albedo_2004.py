"""Apply a bounded spatial physical base color gain only on corroborated
corrected-plane region. Preserve actual existing material relief/joints."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'south-corrected-deck-spatial-albedo-private.json'));o=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];old=o.material_slots[0].material;m=old.copy();m.name=old.name+' corrected plane training calibrated spatial gain';N=m.node_tree.nodes;L=m.node_tree.links
 geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(*D['center'],0.);L.new(geo.outputs['Position'],sub.inputs[0])
 def dot(v):
  n=N.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';n.inputs[1].default_value=(*v,0);L.new(sub.outputs['Vector'],n.inputs[0]);return n.outputs['Value']
 def math(op,a,b):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,q in enumerate((a,b)):
   if isinstance(q,(float,int)):n.inputs[i].default_value=q
   else:L.new(q,n.inputs[i])
  return n.outputs[0]
 x=math('DIVIDE',math('SUBTRACT',dot(D['forward']),D['startAlong']),D['length'])
 y=math('SUBTRACT',1.,math('ADD',math('DIVIDE',dot(D['side']),D['width']),.5))
 co=N.new('ShaderNodeCombineXYZ');L.new(x,co.inputs['X']);L.new(y,co.inputs['Y'])
 im=bpy.data.images.load(str(R/'south-corrected-deck-spatial-albedo-gain-private.png'),check_existing=True);im.colorspace_settings.name='Non-Color';im.pack()
 t=N.new('ShaderNodeTexImage');t.image=im;t.extension='EXTEND';L.new(co.outputs[0],t.inputs['Vector'])
 g=N.new('ShaderNodeVectorMath');g.operation='SCALE';g.inputs['Scale'].default_value=D['encodingScale'];L.new(t.outputs['Color'],g.inputs[0])
 for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
  c=p.inputs['Base Color'];mul=N.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;L.new(g.outputs['Vector'],mul.inputs[2])
  if c.is_linked:L.new(c.links[0].from_socket,mul.inputs[1])
  else:mul.inputs[1].default_value=c.default_value
  L.new(mul.outputs[0],c)
 o.material_slots[0].link='OBJECT';o.material_slots[0].material=m
 return dict(weightedArea=D['weightedAreaM2'],geometryChanged=False,limits=D['limits'])
