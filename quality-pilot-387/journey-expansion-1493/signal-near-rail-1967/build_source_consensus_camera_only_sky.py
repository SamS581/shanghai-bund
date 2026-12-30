"""Camera-only source-fitted dusk sky, train-consensus and measured-depth gated.
The existing world shader remains EXACTLY the other Mix branch, with glossy,
diffuse and transmission unchanged. No geometry/material/light changes.
"""
import bpy,json,numpy as np
from pathlib import Path
def build():
 D=json.load(open(Path.cwd()/'CP1367-camera-sky-unanimous-depth-frozen-private.json'));H=json.load(open(Path.cwd()/'CP1367-camera-sky-unanimous-depth-held-private.json'));assert H['passSource'] and D['nonzeroDepthInSelectedBins']==0
 coef=np.array(D['skyFit']);gate=np.array(D['gate'],dtype=np.float32);assert coef.shape==(11,3) and gate.shape==(45,180) and gate.min()>=0 and gate.max()<=1
 s=bpy.context.scene;assert s.world and s.world.use_nodes;assert s.view_settings.view_transform=='Standard','Source encoded-sRGB fit requires exact Standard transform'
 w=s.world.copy();s.world=w;N,L=w.node_tree.nodes,w.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_WORLD'and n.is_active_output);assert len(out.inputs['Surface'].links)==1;prior=out.inputs['Surface'].links[0].from_socket
 def math(op,a,b=None):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,t in enumerate((a,b)):
   if t is None:continue
   if isinstance(t,(int,float,np.number)):n.inputs[i].default_value=float(t)
   else:L.new(t,n.inputs[i])
  return n.outputs[0]
 # CP1273 verified direction convention, but no glossy branch.
 T=N.new('ShaderNodeTexCoord');V=N.new('ShaderNodeVectorMath');V.operation='SCALE';V.inputs['Scale'].default_value=-1.;L.new(T.outputs['Normal'],V.inputs[0]);S=N.new('ShaderNodeSeparateXYZ');L.new(V.outputs[0],S.inputs[0]);x,y,z=S.outputs;zp=math('MAXIMUM',z,0.);om=math('SUBTRACT',1.,zp);sq=math('MULTIPLY',om,om);z2=math('MULTIPLY',zp,zp)
 basis=[1.,x,y,zp,math('MULTIPLY',x,y),math('MULTIPLY',x,zp),math('MULTIPLY',y,zp),math('SUBTRACT',math('MULTIPLY',x,x),math('MULTIPLY',y,y)),z2,math('MULTIPLY',x,sq),math('MULTIPLY',y,sq)]
 chs=[]
 for channel in coef.T:
  value=0.
  for b,k in zip(basis,channel):value=math('ADD',value,math('MULTIPLY',b,k))
  enc=math('MINIMUM',1.,math('MAXIMUM',0.,value));lo=math('DIVIDE',enc,12.92);hi=math('POWER',math('DIVIDE',math('ADD',enc,.055),1.055),2.4);g=math('GREATER_THAN',enc,.04045);chs.append(math('ADD',math('MULTIPLY',lo,math('SUBTRACT',1.,g)),math('MULTIPLY',hi,g)))
 rgb=N.new('ShaderNodeCombineColor');rgb.mode='RGB'
 for i,ch in enumerate(chs):L.new(ch,rgb.inputs[i])
 bg=N.new('ShaderNodeBackground');L.new(rgb.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.
 # Exact training angular gate; Blender image row 0 is bottom / elevation 0.
 im=bpy.data.images.new('CP1367 source directional sky confidence private',width=180,height=45,alpha=False,float_buffer=True);im.colorspace_settings.name='Non-Color';rgba=np.ones((45,180,4),np.float32);rgba[:,:,:3]=gate[:,:,None];im.pixels.foreach_set(rgba.ravel())
 tex=N.new('ShaderNodeTexImage');tex.image=im;tex.interpolation='Linear';tex.extension='REPEAT'
 u=math('ADD',math('DIVIDE',math('ARCTAN2',y,x),2*np.pi),.5);vv=math('DIVIDE',math('ARCSINE',math('MINIMUM',1.,math('MAXIMUM',-1.,z))),np.pi/2);v=math('MINIMUM',1.-.5/45,math('MAXIMUM',.5/45,vv));uv=N.new('ShaderNodeCombineXYZ');L.new(u,uv.inputs[0]);L.new(v,uv.inputs[1]);L.new(uv.outputs[0],tex.inputs['Vector'])
 sep=N.new('ShaderNodeSeparateColor');L.new(tex.outputs['Color'],sep.inputs['Color']);lp=N.new('ShaderNodeLightPath');factor=math('MULTIPLY',math('MULTIPLY',lp.outputs['Is Camera Ray'],sep.outputs[0]),math('GREATER_THAN',z,0.))
 mix=N.new('ShaderNodeMixShader');L.new(factor,mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(bg.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);bpy.context.view_layer.update()
 return dict(gateSelectedBins=D['selectedBins'],sourceDepthSamples=D['sourceDepthSamples'],sourceTrainingFrames=D['trainingFrames'],sourceSkySamples=D['trainingSkySamples'],sourceHeldWholeViews=len(H['held']),worldViewTransform=s.view_settings.view_transform,priorWorldBranchPreserved=True,cameraOnly=True,glossyDiffuseTransmissionUnchanged=True,limits='Source encoded sky appearance, strictly scoped camera rays; no physically measured atmosphere/light/reflections or horizon repair. Actual matched scene gate pending.')
