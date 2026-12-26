"""Optional physical dual random-phase heightfield normals for the
Huangpu. World meter coordinates, 2 different periods and rotations;
continuous periodic spectral field with no baked source reflection,
or water-plane/geometry/albedo/IOR/roughness modification. Reversible
normal binding, same scene/time-of-day. Source metric radiance-scale
prior only, not measured wave height or exact water appearance."""
import bpy,json,numpy as np,os,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/metric-river-1127/route-spectrum-1466/heightfields-1467';D=json.load(open(p/'water-heightfields-1467-public.json'));assert max(D['independentRelativeScaleDifference'])<.10
ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF');target=b.inputs['Normal'];old=target.links[0].from_socket if target.is_linked else None;assert old is not None
P=n.new('ShaderNodeNewGeometry');P.name='1468 metric water position';height=[];bindings=[]
for j,(q,w) in enumerate(zip(D['fields'],D['blendWeights'])):
 rot=n.new('ShaderNodeVectorRotate');rot.name='1468 distinct spectral tile rotation '+str(j);rot.rotation_type='AXIS_ANGLE';rot.inputs['Axis'].default_value=(0,0,1);rot.inputs['Angle'].default_value=math.radians(0 if j==0 else 17);l.new(P.outputs['Position'],rot.inputs['Vector'])
 scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.name='1468 world meter period '+str(j);scale.inputs['Scale'].default_value=1/q['periodM'];l.new(rot.outputs['Vector'],scale.inputs[0]);off=n.new('ShaderNodeVectorMath');off.operation='ADD';off.inputs[1].default_value=(.137,.421,0)if j==0 else(.618,.193,0);l.new(scale.outputs[0],off.inputs[0]);tex=n.new('ShaderNodeTexImage');tex.name='1468 random phase heightfield '+str(j);tex.image=bpy.data.images.load(str(p/q['heightFile']),check_existing=True);tex.image.colorspace_settings.name='Non-Color';tex.interpolation='Linear';tex.extension='REPEAT';tex.projection='FLAT';l.new(off.outputs[0],tex.inputs[0])
 m=n.new('ShaderNodeMath');m.name='1468 physical height in meters';m.operation='MULTIPLY';m.inputs[1].default_value=float(w*q['heightSpanM']);l.new(tex.outputs['Color'],m.inputs[0]);height.append(m.outputs[0]);bindings.append((tex,tex.image,m,w,q))
a=n.new('ShaderNodeMath');a.operation='ADD';l.new(height[0],a.inputs[0]);l.new(height[1],a.inputs[1]);bump=n.new('ShaderNodeBump');bump.name='1468 dual spectral metric physical normal';bump.inputs['Strength'].default_value=1.;bump.inputs['Distance'].default_value=1.;l.new(a.outputs[0],bump.inputs['Height']);prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);on=os.getenv('BUND_RIVER_FFT_1468','0')=='1';phase=os.getenv('BUND_RIVER_MOTION_PHASE_1470','')
 if on and phase in ('0','1','2'):
  d=p/'motion-1470';M=json.load(open(d/'spectral-motion-1470-public.json'))
  for j,(tex,oldim,m,w,q) in enumerate(bindings):
   f=M['fields'][j]['phaseRows'][int(phase)]['file'];tex.image=bpy.data.images.load(str(d/f),check_existing=True);tex.image.colorspace_settings.name='Non-Color';m.inputs[1].default_value=float(w*M['fields'][j]['sharedHeightSpanM'])
 else:
  for tex,oldim,m,w,q in bindings:tex.image=oldim;m.inputs[1].default_value=float(w*q['heightSpanM'])
 for link in list(target.links):l.remove(link)
 l.new(bump.outputs['Normal'] if on else old,target)
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'material':ma.name,'reversibleNormalOnly':True,'heightPeriodsM':[q['periodM']for q in D['fields']],'blendWeights':D['blendWeights'],'sourceWorldMetricCorrelationM':D['fitNearRadianceCorrelationM'],'limits':'Optional actual physical normal perturbation using two continuous periodic random phase heightfields, rotations, and different periods. No geometry, albedo, roughness or IOR change. Source-derived radiance scale proxy, inferred water amplitudes; actual source reserve and translated walk test required.'};(p/'scene-1468-public.json').write_text(json.dumps(rep,indent=2));print('1468 river physical spectral normals',rep,flush=True)
