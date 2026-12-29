"""Reversible source-calibrated warm-white optical reflection supplement.
The physical river BSDF and secondary rays remain unchanged. World-position
modulation and camera depression derive from source appearance observations,
not invented luminaires or measured water dynamics. No holdouts used in fit.
"""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.loads((R/'original-corridor-middle-white-water-reflection-fit-private.json').read_text());assert D['accepted'] and D['trainingViews']>=5 and D['leaveOneMaxDeg']<7
 m=bpy.data.materials.get('2004 original corridor nonperiodic dusk river trial');assert m and m.use_nodes;N,L=m.node_tree.nodes,m.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_MATERIAL'and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
 def math(op,a,b=None):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,x in enumerate((a,b)):
   if x is None:continue
   if isinstance(x,(int,float,np.number)):n.inputs[i].default_value=float(x)
   else:L.new(x,n.inputs[i])
  return n.outputs[0]
 def vec(op,a,b=None):
  n=N.new('ShaderNodeVectorMath');n.operation=op
  for i,x in enumerate((a,b)):
   if x is None:continue
   if isinstance(x,(list,tuple)):n.inputs[i].default_value=x
   else:L.new(x,n.inputs[i])
  return n.outputs['Value'] if op=='DOT_PRODUCT' else n.outputs['Vector']
 G=N.new('ShaderNodeNewGeometry');C=N.new('ShaderNodeVectorTransform');C.vector_type='POINT';C.convert_from='CAMERA';C.convert_to='WORLD';C.inputs[0].default_value=(0,0,0);cam=C.outputs[0];delta=vec('SUBTRACT',G.outputs['Position'],cam);direction=vec('NORMALIZE',vec('MULTIPLY',delta,(1,1,0)));xy=D['apparentEmitterXY'];toward=vec('NORMALIZE',vec('MULTIPLY',vec('SUBTRACT',(xy[0],xy[1],0),cam),(1,1,0)));cosine=vec('DOT_PRODUCT',direction,toward);err=math('MAXIMUM',0.,math('SUBTRACT',1.,cosine));sigma=max(.018,D['bandSpreadRad']*.84)
 # Broken transverse streaks remain fixed in world space. The observed neutral
 # training gradient anisotropy is a statistical visual guide, not wave speed.
 Q=N.new('ShaderNodeTexNoise');Q.inputs['Scale'].default_value=1.25;Q.inputs['Detail'].default_value=3.;Q.inputs['Roughness'].default_value=.65;Q.inputs['Distortion'].default_value=.35;L.new(vec('MULTIPLY',G.outputs['Position'],(2.8,.24,1)),Q.inputs[0]);F=N.new('ShaderNodeMapRange');F.inputs['From Min'].default_value=.22;F.inputs['From Max'].default_value=.78;F.inputs['To Min'].default_value=.18;F.inputs['To Max'].default_value=1.0;F.clamp=True;L.new(Q.outputs['Fac'],F.inputs[0]);scale=math('DIVIDE',-1/(sigma*sigma),math('ADD',.65,math('MULTIPLY',Q.outputs['Fac'],.8)));band=math('EXPONENT',math('MULTIPLY',err,scale))
 # Depression-angle falloff constrained by observed source intensity profile.
 S=N.new('ShaderNodeSeparateXYZ');L.new(delta,S.inputs[0]);hyp=math('SQRT',math('ADD',math('MULTIPLY',S.outputs[0],S.outputs[0]),math('MULTIPLY',S.outputs[1],S.outputs[1])));dep=math('ARCTAN2',math('MULTIPLY',S.outputs[2],-1.),math('MAXIMUM',hyp,.001));profile=D['intensityProfile'];far=float(np.median(profile[:2]));near=float(np.median(profile[-2:]));F0=N.new('ShaderNodeMapRange');F0.inputs['From Min'].default_value=.05;F0.inputs['From Max'].default_value=.35;F0.inputs['To Min'].default_value=1.;F0.inputs['To Max'].default_value=max(.45,min(1.,near/far));F0.clamp=True;L.new(dep,F0.inputs[0]);lp=N.new('ShaderNodeLightPath');alpha=math('MULTIPLY',math('MINIMUM',.85,math('MULTIPLY',math('MULTIPLY',band,F.outputs[0]),math('MULTIPLY',.80,F0.outputs[0]))),lp.outputs['Is Camera Ray']);src=np.asarray(D['medianSourceRGB']);rgb=np.where(src<=.04045,src/12.92,((src+.055)/1.055)**2.4);E=N.new('ShaderNodeEmission');E.inputs[0].default_value=(*rgb,1.);E.inputs[1].default_value=1.;M=N.new('ShaderNodeMixShader');L.new(alpha,M.inputs[0]);L.new(prior,M.inputs[1]);L.new(E.outputs[0],M.inputs[2]);L.new(M.outputs[0],out.inputs['Surface']);return dict(trainingViews=D['trainingViews'],samples=D['samples'],sigmaRad=sigma,angularFadeNear=float(F0.inputs['To Max'].default_value),newPhysicalLamps=0,physicalBSDFAndSecondaryRaysRetained=True,limits='Source-fitted camera-visible warm-white water reflection optical approximation; prior scene lighting and underlying physical river material unchanged. Not a new actual emitter, true measured water normals or dynamic waves.')
