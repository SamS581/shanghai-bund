"""Direct directional polynomial source-sky evaluation instead of an image
UV lookup. Reuses middle-region training-only fitted coefficients, later independent
source view required. Preserve diffuse lighting and water geometry.
"""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-middle-dusk-sky-fit-private.json'));coef=np.asarray(D['coefficients']);assert coef.shape==(11,3);s=bpy.context.scene;w=s.world.copy();s.world=w;w.use_nodes=True;N,L=w.node_tree.nodes,w.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_WORLD'and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
 def math(op,a,b=None):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,t in enumerate((a,b)):
   if t is None:continue
   if isinstance(t,(int,float,np.number)):n.inputs[i].default_value=float(t)
   else:L.new(t,n.inputs[i])
  return n.outputs[0]
 T=N.new('ShaderNodeTexCoord');V=N.new('ShaderNodeVectorMath');V.operation='SCALE';V.inputs['Scale'].default_value=-1.;L.new(T.outputs['Normal'],V.inputs[0]);S=N.new('ShaderNodeSeparateXYZ');L.new(V.outputs[0],S.inputs[0]);x,y,z=S.outputs;z=math('MAXIMUM',z,0.);oneMinus=math('SUBTRACT',1.,z);sq=math('MULTIPLY',oneMinus,oneMinus);z2=math('MULTIPLY',z,z)
 basis=[1.,x,y,z,math('MULTIPLY',x,y),math('MULTIPLY',x,z),math('MULTIPLY',y,z),math('SUBTRACT',math('MULTIPLY',x,x),math('MULTIPLY',y,y)),z2,math('MULTIPLY',x,sq),math('MULTIPLY',y,sq)]
 channels=[]
 for channel in coef.T:
  value=0.
  for b,k in zip(basis,channel):value=math('ADD',value,math('MULTIPLY',b,k))
  enc=math('MINIMUM',1.,math('MAXIMUM',0.,value));lo=math('DIVIDE',enc,12.92);hi=math('POWER',math('DIVIDE',math('ADD',enc,.055),1.055),2.4);gate=math('GREATER_THAN',enc,.04045);lin=math('ADD',math('MULTIPLY',lo,math('SUBTRACT',1.,gate)),math('MULTIPLY',hi,gate));channels.append(lin)
 rgb=N.new('ShaderNodeCombineColor');rgb.mode='RGB'
 for i,ch in enumerate(channels):L.new(ch,rgb.inputs[i])
 bg=N.new('ShaderNodeBackground');L.new(rgb.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.;lp=N.new('ShaderNodeLightPath');f=math('MAXIMUM',lp.outputs['Is Camera Ray'],lp.outputs['Is Glossy Ray']);mix=N.new('ShaderNodeMixShader');L.new(f,mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(bg.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);bpy.context.view_layer.update();return dict(trainingFrames=D['trainingFrames'],trainingSamples=D['trainingSamples'],viewTransform=s.view_settings.view_transform,limits='Analytical re-evaluation of middle-region training-only directional source sky fit; exact encoded-to-linear sRGB conversion. No changed diffuse illumination, water geometry or true HDR radiometry. Not yet selected; must compare independent actual source renders.')
