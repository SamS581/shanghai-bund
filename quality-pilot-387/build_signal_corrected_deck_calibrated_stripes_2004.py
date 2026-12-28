"""Visually test training-correlated paving band plan on the actual visible
graded stone deck without altering geometry, existing joint texture or relief."""
import json,bpy,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'south-corrected-deck-calibrated-stripes-private.json'));center=D['center'];F=D['forward'];U=D['side'];obj=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];assert len(obj.material_slots)==1
 old=obj.material_slots[0].material;assert old and old.use_nodes;m=old.copy();m.name=old.name+' training-render calibrated stripe diagnostic';N=m.node_tree.nodes;L=m.node_tree.links;out=[n for n in N if n.type=='BSDF_PRINCIPLED'];assert out
 geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(*center,0.);L.new(geo.outputs['Position'],sub.inputs[0])
 def dot(v):
  n=N.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';n.inputs[1].default_value=(*v,0);L.new(sub.outputs['Vector'],n.inputs[0]);return n.outputs['Value']
 def math(op,a,b=0):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,v in enumerate((a,b)):
   if isinstance(v,(float,int)):n.inputs[i].default_value=v
   else:L.new(v,n.inputs[i])
  return n.outputs[0]
 x=dot(F);y=dot(U);absY=math('ABSOLUTE',y);sideMask=math('MINIMUM',1.,math('MAXIMUM',0.,math('DIVIDE',math('SUBTRACT',D['width']/2,absY),.25)));plan=0.;mixBand=0.
 for band in D['stripes']:
  # Narrow physically shaded transition, not hard image cutout.
  line=math('SUBTRACT',math('SUBTRACT',x,band['centerM']),math('MULTIPLY',y,band['slope']))
  distance=math('ABSOLUTE',line);edge=math('DIVIDE',math('SUBTRACT',band['widthM']/2+.025,distance),.05);inside=math('MINIMUM',1.,math('MAXIMUM',0.,edge));delta=1.-band['physicalColorMultiplier'];reduction=math('MULTIPLY',inside,delta);plan=math('MAXIMUM',plan,reduction);mixBand=math('MAXIMUM',mixBand,inside)
 localX=math('MINIMUM',math('SUBTRACT',x,D['startAlong']),math('SUBTRACT',D['startAlong']+D['length'],x));xmask=math('MINIMUM',1.,math('MAXIMUM',0.,math('DIVIDE',localX,.20)));local=math('MULTIPLY',sideMask,xmask);base=math('MULTIPLY',math('SUBTRACT',1.,mixBand),D['flankMaterialRatio']-1.);delta=math('SUBTRACT',base,plan);factor=math('ADD',1.,math('MULTIPLY',local,delta))
 for p in out:
  c=p.inputs['Base Color'];mul=N.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;L.new(factor,mul.inputs[2])
  if c.is_linked:L.new(c.links[0].from_socket,mul.inputs[1])
  else:mul.inputs[1].default_value=c.default_value
  L.new(mul.outputs[0],c)
 obj.material_slots[0].link='OBJECT';obj.material_slots[0].material=m
 return dict(stripeCount=len(D['stripes']),trainingViewCounts=[len(q.get('trainingCalibration',[])) for q in D['stripes']],geometryChanged=False,limits=D['limits'])

