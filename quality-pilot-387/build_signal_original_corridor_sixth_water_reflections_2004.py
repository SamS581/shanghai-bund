"""Reversible view-dependent optical dusk water reflection trial from eleven
native training views. Actual emitter bearing/color inferred, not recovered
physical lighting or water motion. Camera rays only; underlying BSDF remains
the previous material for lighting and secondary rays."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(variant=2):
 assert variant in (1,2)
 D=json.load(open(R/'original-corridor-sixth-water-reflection-fits-private.json'));assert len(D)==2
 m=bpy.data.materials.get('2004 original corridor nonperiodic dusk river trial');assert m and m.use_nodes
 N,L=m.node_tree.nodes,m.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_MATERIAL' and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
 def math(op,a,b=None):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,s in enumerate((a,b)):
   if s is None:continue
   if isinstance(s,(int,float)):n.inputs[i].default_value=s
   else:L.new(s,n.inputs[i])
  return n.outputs[0]
 def vec(op,a,b=None):
  n=N.new('ShaderNodeVectorMath');n.operation=op
  for i,s in enumerate((a,b)):
   if s is None:continue
   if isinstance(s,(list,tuple)):n.inputs[i].default_value=s
   else:L.new(s,n.inputs[i])
  return n.outputs['Value'] if op=='DOT_PRODUCT' else n.outputs['Vector']
 G=N.new('ShaderNodeNewGeometry');C=N.new('ShaderNodeVectorTransform');C.vector_type='POINT';C.convert_from='CAMERA';C.convert_to='WORLD';C.inputs[0].default_value=(0,0,0)
 cam=C.outputs[0];dir=vec('NORMALIZE',vec('MULTIPLY',vec('SUBTRACT',G.outputs['Position'],cam),(1,1,0)))
 world=vec('MULTIPLY',G.outputs['Position'],(.25,2.7,1.) if variant==1 else (2.4,.15,1.));noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.8 if variant==1 else .55;noise.inputs['Detail'].default_value=3.0;noise.inputs['Roughness'].default_value=.65;L.new(world,noise.inputs[0]);mod=math('ADD',.30,math('MULTIPLY',noise.outputs['Fac'],1.2))
 if variant==2:
  # Measured photo vertical variation is about 1.7–2x horizontal; long
  # nonperiodic streak modulation is an optical approximation in world coordinates.
  nr=N.new('ShaderNodeMapRange');nr.inputs['From Min'].default_value=.22;nr.inputs['From Max'].default_value=.78;nr.inputs['To Min'].default_value=.27;nr.inputs['To Max'].default_value=1.16;L.new(noise.outputs['Fac'],nr.inputs[0]);mod=nr.outputs[0]
 lp=N.new('ShaderNodeLightPath');prev=prior;records=[]
 for rec in D:
  xy=rec['apparentEmitterXY'];toward=vec('NORMALIZE',vec('MULTIPLY',vec('SUBTRACT',(xy[0],xy[1],0),cam),(1,1,0)))
  delta=math('MAXIMUM',0.,math('SUBTRACT',1.,vec('DOT_PRODUCT',dir,toward)));sigma=max(.018,rec['bandSpreadRad']*.84);scale=-1/(sigma*sigma)
  if variant==2:scale=math('DIVIDE',scale,math('ADD',.60,math('MULTIPLY',noise.outputs['Fac'],.85)))
  band=math('EXPONENT',math('MULTIPLY',delta,scale))
  alpha=math('MINIMUM',.90,math('MULTIPLY',band,mod));alpha=math('MULTIPLY',alpha,lp.outputs['Is Camera Ray'])
  src=np.asarray(rec['medianSourceRGB']);rgb=np.where(src<=.04045,src/12.92,((src+.055)/1.055)**2.4)
  E=N.new('ShaderNodeEmission');E.inputs['Color'].default_value=(*np.clip(rgb*1.15,0,1),1.);E.inputs['Strength'].default_value=1.1
  M=N.new('ShaderNodeMixShader');L.new(alpha,M.inputs[0]);L.new(prev,M.inputs[1]);L.new(E.outputs[0],M.inputs[2]);prev=M.outputs[0];records.append(dict(kind=rec['kind'],trainingViews=rec['trainingViews'],angularSigmaRad=sigma,leaveOneMedianDeg=rec['leaveOneMedianDeg']))
 L.new(prev,out.inputs['Surface']);return dict(variant=variant,bands=records,limits='Source-fitted apparent color and emitter bearing, dynamic perspective via camera location and fixed-world streak modulation. Camera-only optical approximation, no real wave motion or radiometry claim; raw heldout render validation required.')
