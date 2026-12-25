"""West generic night facade fallback. A stable whole-pane/suite light
state replaces continuous per-fragment noise that produced broken speckles.
Calibrated only to aggregate bright-area/colour distributions of two
2024/25 training photos, not actual window identities or photometry.
Measured city radiance and all day/dusk materials remain untouched."""
import bpy,json
from pathlib import Path
p=Path('quality-pilot-387/west-night-window-prior-946')
prior=json.load(open(p/'window-prior-946-public.json'))
names=['407 west night context masonry with modeled window relief','407 west night context glass curtainwall']
rows=[]
for name in names:
 ma=bpy.data.materials.get(name)
 if not ma:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF')
 if not b or n.get('947 prior toggle'):continue
 orig=b.inputs['Emission Strength'].links[0].from_socket;mask=n['Math.020'].outputs[0];UV=n['Separate XYZ.001'];obj=n['Object Info']
 def math(op,a,c=0.):
  node=n.new('ShaderNodeMath');node.operation=op
  for i,v in enumerate((a,c)):
   if isinstance(v,(float,int)):node.inputs[i].default_value=float(v)
   else:l.new(v,node.inputs[i])
  return node.outputs[0]
 def comb(a,c,e):
  node=n.new('ShaderNodeCombineXYZ')
  for i,v in enumerate((a,c,e)):
   if isinstance(v,(float,int)):node.inputs[i].default_value=float(v)
   else:l.new(v,node.inputs[i])
  return node.outputs[0]
 def hash3(a,c,e):
  w=n.new('ShaderNodeTexWhiteNoise');w.noise_dimensions='3D';l.new(comb(a,c,e),w.inputs['Vector']);return w.outputs['Value']
 x=math('FLOOR',UV.outputs['X']);y=math('FLOOR',UV.outputs['Y'])
 # Object Info Random ensures distinct buildings even where pass_index is zero.
 oi=math('ADD',obj.outputs['Object Index'],math('MULTIPLY',obj.outputs['Random'],113.))
 cell=hash3(x,y,math('ADD',oi,1.));floor=hash3(0.,y,math('ADD',oi,54.));suite=hash3(math('FLOOR',math('DIVIDE',x,3.)),y,math('ADD',oi,17.));building=hash3(2.,1.,oi)
 # Whole windows, with modest correlated three-window suites and brighter
 # floors, independent of camera, frame, pixel and surface sampling.
 # Population mean ~20% of modeled apertures, source visible area ~7.6%.
 pcell=math('ADD',.04,math('ADD',math('MULTIPLY',floor,.14),math('MULTIPLY',building,.06)))
 on=math('MAXIMUM',math('LESS_THAN',cell,pcell),math('LESS_THAN',suite,.07))
 seed=hash3(x,y,math('ADD',oi,93.));hot=math('GREATER_THAN',seed,.85)
 strength=math('MULTIPLY',mask,math('MULTIPLY',on,math('ADD',math('ADD',.045,math('MULTIPLY',.15,seed)),math('MULTIPLY',.67,hot))))
 palette=hash3(math('FLOOR',math('DIVIDE',x,3.)),y,math('ADD',oi,121.))
 mix=n.new('ShaderNodeMixRGB');mix.blend_type='MIX';l.new(math('GREATER_THAN',palette,.47),mix.inputs[0]);mix.inputs[1].default_value=(.61,.86,1.,1);mix.inputs[2].default_value=(1.,.78,.44,1)
 # Reversible blend, with original scalar/color exactly preserved off.
 toggle=n.new('ShaderNodeValue');toggle.name='947 prior toggle';toggle.outputs[0].default_value=0.
 oldcol=tuple(b.inputs['Emission Color'].default_value)
 oldlink=b.inputs['Emission Color'].links[0].from_socket if b.inputs['Emission Color'].is_linked else None
 color=n.new('ShaderNodeMixRGB');color.blend_type='MIX';l.new(toggle.outputs[0],color.inputs[0]);color.inputs[1].default_value=oldcol
 if oldlink:l.new(oldlink,color.inputs[1])
 l.new(mix.outputs[0],color.inputs[2]);l.new(color.outputs[0],b.inputs['Emission Color'])
 new=math('ADD',math('MULTIPLY',orig,math('SUBTRACT',1.,toggle.outputs[0])),math('MULTIPLY',strength,toggle.outputs[0]));l.new(new,b.inputs['Emission Strength'])
 rows.append({'material':name,'oldEmissionColor':oldcol,'sourceMedianBrightArea':prior['brightAreaFractionQuantiles'][2],'estimatedMeanWindowProbability':.20})
assert rows
(p/'scene-947-public.json').write_text(json.dumps({'materials':rows,'limits':'Procedural fallback only. Stable per modeled window/suite, approximate brightness prior from contemporary training imagery. No observed window state or scene-wide realism claim.'},indent=2));print('947 patched',rows,flush=True)
