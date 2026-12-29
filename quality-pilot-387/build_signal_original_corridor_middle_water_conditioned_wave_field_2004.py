"""Physical river slope variation from original stochastic metric-spectrum ripples.
Existing source optical reflection bearings/hues retained, no new emission or
luminaires; only breakup modulation and physical water micro-surface changed.
"""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.loads((R/'original-corridor-middle-water-conditioned-wave-field-metadata-private.json').read_text());A=json.loads((R/'original-corridor-middle-water-conditioned-spectrum-private.json').read_text());assert A['qualifiedScaleAgreement']and A['qualifiedAnisotropyAgreement']
 prior=bpy.data.materials['2004 original corridor nonperiodic dusk river trial'];assert prior.use_nodes;m=prior.copy();m.name='2004 middle source-conditioned stochastic metric wave field';N,L=m.node_tree.nodes,m.node_tree.links
 objs=[]
 for name in ('2004 public-map north scenic water','1691 separate physical trial water datum','2004 supported near-river geometric ripple pilot'):
  q=bpy.data.objects.get(name)
  if q is None or q.type!='MESH':continue
  v=np.empty(len(q.data.vertices)*3,dtype=np.float32);q.data.vertices.foreach_get('co',v);V=v.reshape(-1,3);M=np.asarray(q.matrix_world);z=(V@M[:3,:3].T+M[:3,3])[:,2];slots=[i for i,a in enumerate(q.data.materials)if a==prior]
  if not slots:continue
  assert abs(float(np.median(z))-A["conditionalDatumM"])<.08,'Actual physical water datum materially differs from approximate source plane; refit source first'
  q.data=q.data.copy()
  for i in slots:q.data.materials[i]=m
  objs.append(dict(object=name,vertices=len(V),physicalDatumMedianZ=float(np.median(z)),geometryUnchanged=True))
 assert len(objs)>=2
 p=next(n for n in N if n.type=='BSDF_PRINCIPLED');assert abs(p.inputs['IOR'].default_value-1.333)<.03
 G=N.new('ShaderNodeNewGeometry')
 # Coordinate basis from training patch tangent/outward axes. Weak source
 # metric anisotropy is retained; fields have independent phases and periods,
 # rather than image-space stretched repeating bands.
 C=json.loads((R/'original-corridor-middle-water-metric-patch-cameras-private.json').read_text());axis=np.mean([q['axisAlong']for q in C if q['role']=='train'and q['outwardOffsetM']==8.],0);axis/=np.linalg.norm(axis);side=np.array([axis[1],-axis[0],0.])
 def math(op,a,b=None):
  n=N.new('ShaderNodeMath');n.operation=op
  for i,z in enumerate((a,b)):
   if z is None:continue
   if isinstance(z,(float,int)):n.inputs[i].default_value=z
   else:L.new(z,n.inputs[i])
  return n.outputs[0]
 U=N.new('ShaderNodeVectorMath');U.operation='DOT_PRODUCT';U.inputs[1].default_value=axis;L.new(G.outputs['Position'],U.inputs[0]);V=N.new('ShaderNodeVectorMath');V.operation='DOT_PRODUCT';V.inputs[1].default_value=side;L.new(G.outputs['Position'],V.inputs[0]);coords=N.new('ShaderNodeCombineXYZ');L.new(U.outputs['Value'],coords.inputs[0]);L.new(V.outputs['Value'],coords.inputs[1]);heights=[];mods=[]
 for q in D['fields']:
  sc=N.new('ShaderNodeVectorMath');sc.operation='SCALE';sc.inputs['Scale'].default_value=1./q['periodM'];L.new(coords.outputs[0],sc.inputs[0])
  for kind,out in [('height',heights),('modulation',mods)]:
   tex=N.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(R/f'original-corridor-middle-water-conditioned-wave-{q["index"]}-{kind}.png'),check_existing=True);tex.image.colorspace_settings.name='Non-Color';tex.image.pack();tex.extension='REPEAT';tex.interpolation='Linear';L.new(sc.outputs[0],tex.inputs['Vector'])
   out.append(math('MULTIPLY',math('SUBTRACT',tex.outputs['Color'],.5),float(q['heightRangeM'])*.70710678) if kind=='height'else tex.outputs['Color'])
 h=math('ADD',*heights);bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=1.;bump.inputs['Distance'].default_value=1.;L.new(h,bump.inputs['Height']);L.new(bump.outputs['Normal'],p.inputs['Normal'])
 # Physical Fresnel IOR and existing source body colors unchanged. Retain
 # underlying microfacet roughness exactly; macro ripple variation comes
 # from the source-conditioned generated slope field.
 rr=p.inputs['Roughness'].links[0].from_node if p.inputs['Roughness'].is_linked else None;roughChanged=False
 if rr and rr.type=='MAP_RANGE'and abs(rr.inputs['To Min'].default_value-.15)<.01 and abs(rr.inputs['To Max'].default_value-.31)<.01:
  pass # preserve actual prior roughness exactly in this isolated trial
 # Preserve existing pink/blue optical emitter bearings, hue and camera-only
 # masks. Replace only their old image-stretched noise brightness modulation
 # with the shared statistically source-grounded metric wave slope field.
 mod=math('MULTIPLY',math('ADD',*mods),.5);modulated=[]
 for n in list(N):
  if n.type=='MAP_RANGE'and abs(n.inputs['To Min'].default_value-.27)<.01 and abs(n.inputs['To Max'].default_value-1.16)<.01 and abs(n.inputs['From Min'].default_value-.22)<.01 and abs(n.inputs['From Max'].default_value-.78)<.01:
   L.new(mod,n.inputs['Value']);modulated.append(n.name)
 assert len(modulated)==1,'Exact prior reflection modulation node not identified, do not alter arbitrary shader'
 return dict(waterObjects=objs,sourceMedianWavelengthM=D['sourceMedianWavelengthM'],assumedRmsSlope=D['assumedRmsSlope'],fields=D['fields'],ior=p.inputs['IOR'].default_value,roughnessRangeChanged=roughChanged,opticalModulationNodes=len(modulated),existingHueBearingAndLightsUnchanged=True,limits='Inferred physical slope field from observed brightness spectrum, not recovered wave dynamics. Existing source optical bands remain approximate and camera-only; only their fine breakup modulation changes.')
