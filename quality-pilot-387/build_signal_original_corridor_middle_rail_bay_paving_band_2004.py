"""One measured cross-deck dark granite band, localized to one physical deck.
Preserves all existing native photo/material detail, roughness, normal, UV, geometry.
No emissive changes and no artificial texture projection."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 A=json.loads((R/'original-corridor-middle-rail-bay-paving-band-fit-private.json').read_text());C=json.loads((R/'original-corridor-middle-rail-bay-paving-band-color-private.json').read_text());n=A['normal'];lo,hi=sorted(A['edgeOffsets']);assert .4<hi-lo<1.1
 ratios=np.median([q['relativeRGB'] for q in C.values()],axis=0);assert np.all((ratios>.12)&(ratios<.7))
 obj=bpy.data.objects['2004 fourth corridor corridor refined upper promenade paving'];assert obj.type=='MESH'
 # Do not mutate any material used by neighboring deck meshes. Geometry and all UVs preserved.
 obj.data=obj.data.copy();changed=[]
 for i,old in enumerate(list(obj.data.materials)):
  if old is None or not old.use_nodes:continue
  m=old.copy();m.name=old.name+' CP1286 localized real dark granite band';obj.data.materials[i]=m;N=m.node_tree.nodes;L=m.node_tree.links
  geom=N.new('ShaderNodeNewGeometry');dot=N.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=(*n,0.);L.new(geom.outputs['Position'],dot.inputs[0])
  # Two smoothly antialiased 1 cm stone edges, in metres, not camera coordinates.
  def ramp(v0,v1,out0,out1):
   r=N.new('ShaderNodeMapRange');r.clamp=True;r.interpolation_type='SMOOTHERSTEP';L.new(dot.outputs['Value'],r.inputs['Value']);r.inputs['From Min'].default_value=v0;r.inputs['From Max'].default_value=v1;r.inputs['To Min'].default_value=out0;r.inputs['To Max'].default_value=out1;return r.outputs['Result']
  mask=N.new('ShaderNodeMath');mask.operation='MULTIPLY';L.new(ramp(lo-.01,lo+.01,0,1),mask.inputs[0]);L.new(ramp(hi-.01,hi+.01,1,0),mask.inputs[1])
  for p in [x for x in N if x.type=='BSDF_PRINCIPLED']:
   target=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[2].default_value=(*ratios,1.);L.new(mask.outputs[0],mix.inputs[0])
   if target.is_linked:L.new(target.links[0].from_socket,mix.inputs[1])
   else:mix.inputs[1].default_value=target.default_value
   L.new(mix.outputs[0],target)
  changed.append(m.name)
 assert changed;return dict(materialCopies=changed,measuredBandWidthM=float(hi-lo),relativeLinearRGB=ratios.tolist(),shadeAndPhysicalGeometryUnchanged=True,limits='Local dark band from real training contrasts, not an absolute calibrated albedo measurement.')
