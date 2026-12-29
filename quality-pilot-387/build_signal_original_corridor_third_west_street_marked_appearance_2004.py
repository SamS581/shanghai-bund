"""Masked source-coherent regional road appearances on existing world
coordinates. Does not change geometry, curb, street grade or actual lighting.
Dusk trial only; all raw support masks preserved."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-third-west-street-marked-appearance-atlas-metrics-private.json'));result=[]
 for q in D:
  o=bpy.data.objects.get(q['object'])
  if not o or o.type!='MESH':continue
  idx=q['index'];lo,hi=np.array(q['boundsXY']);span=hi-lo;o.data=o.data.copy();used=0
  for slot,old in enumerate(list(o.data.materials)):
   if not old or not old.use_nodes or not any(n.type=='BSDF_PRINCIPLED' for n in old.node_tree.nodes):continue
   m=old.copy();m.name=f'2004 west road source appearance {idx}-{slot}';N,L=m.node_tree.nodes,m.node_tree.links;pr=next(n for n in N if n.type=='BSDF_PRINCIPLED');G=N.new('ShaderNodeNewGeometry');S=N.new('ShaderNodeVectorMath');S.operation='SUBTRACT';S.inputs[1].default_value=(lo[0],lo[1],0);L.new(G.outputs['Position'],S.inputs[0]);V=N.new('ShaderNodeVectorMath');V.operation='MULTIPLY';V.inputs[1].default_value=(1/span[0],1/span[1],0);L.new(S.outputs[0],V.inputs[0])
   def im(suffix,mask=False):
    T=N.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/f'original-corridor-third-west-street-marked-appearance-{idx}-{suffix}'),check_existing=True)
    if mask:T.image.colorspace_settings.name='Non-Color'
    T.image.pack();T.extension='CLIP';L.new(V.outputs[0],T.inputs['Vector']);return T
   T=im('atlas-private.jpg');Q=im('mask-private.png',True);F=N.new('ShaderNodeMath');F.operation='MULTIPLY';F.inputs[1].default_value=.78;L.new(Q.outputs[0],F.inputs[0])
   for key,gain in [('Base Color',1.1),('Emission Color',.38)]:
    inp=pr.inputs[key];orig=inp.links[0].from_socket if inp.is_linked else None;color=inp.default_value[:];X=N.new('ShaderNodeMixRGB');L.new(F.outputs[0],X.inputs[0]);g=N.new('ShaderNodeVectorMath');g.operation='SCALE';g.inputs['Scale'].default_value=gain;L.new(T.outputs[0],g.inputs[0]);L.new(g.outputs[0],X.inputs[2]);L.new(X.outputs[0],inp)
    if orig:L.new(orig,X.inputs[1])
    else:X.inputs[1].default_value=color
   # The atlas captures appearance in the dusk street, not intrinsic
   # asphalt albedo. A bounded weak emissive term preserves observed warmth
   # while leaving unobserved areas and other lighting modes unchanged.
   strength=pr.inputs['Emission Strength'];prev=strength.links[0].from_socket if strength.is_linked else None;v=float(strength.default_value)
   rem=N.new('ShaderNodeMath');rem.operation='SUBTRACT';rem.inputs[0].default_value=1.;L.new(F.outputs[0],rem.inputs[1]);oldTerm=N.new('ShaderNodeMath');oldTerm.operation='MULTIPLY';L.new(rem.outputs[0],oldTerm.inputs[0])
   if prev:L.new(prev,oldTerm.inputs[1])
   else:oldTerm.inputs[1].default_value=v
   newTerm=N.new('ShaderNodeMath');newTerm.operation='MULTIPLY';newTerm.inputs[1].default_value=.38;L.new(F.outputs[0],newTerm.inputs[0]);add=N.new('ShaderNodeMath');add.operation='ADD';L.new(oldTerm.outputs[0],add.inputs[0]);L.new(newTerm.outputs[0],add.inputs[1]);L.new(add.outputs[0],strength)
   o.data.materials[slot]=m;used+=1
  result.append(dict(object=o.name,materials=used,directSupportM2=q['directSupportedM2']))
 bpy.context.view_layer.update();return dict(layers=result,limits='Static source-colors projected onto existing approximate mapped road. Unsupported areas unchanged, separate dusk appearance variant, no geometry survey.')
