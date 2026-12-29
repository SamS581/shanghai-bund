"""Source-qualified continuous local dark granite band network.
Add only eight newly qualified spans, retaining the earlier independently
qualified CP1287 band; no photo atlas, ghosts, geometry, or lights introduced.
"""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 A=json.loads((R/'original-corridor-middle-paving-continuous-band-fit-private.json').read_text());H=json.loads((R/'original-corridor-middle-paving-continuous-band-heldout-private.json').read_text());assert all(q['qualified'] for q in H['bands'])
 prior=json.loads((R/'original-corridor-middle-rail-bay-paving-band-fit-private.json').read_text());G=np.load(R/'original-corridor-middle-paving-continuous-source-grid-private.npz');world=G['world']
 # Find the existing single band by evaluating its intersection with the
 # corroborated training samples. This avoids double-darkening that material.
 pnorm=np.array(prior['normal']);plo,phi=sorted(prior['edgeOffsets']);mid=(plo+phi)/2
 distances=[]
 for q in A['selected']:
  z=np.array(q['sourceEdgeSamples']);p=(world[z[:,1],z[:,0],:2]+world[z[:,2],z[:,0],:2])/2;distances.append(abs(float(np.median(p@pnorm))-mid))
 skip=A['selected'][int(np.argmin(distances))]['index'];assert min(distances)<.35
 selected=[q for q in A['selected'] if q['index']!=skip];assert len(selected)==8
 changes=[]
 for reg in ('third','fourth'):
  obj=bpy.data.objects[f'2004 {reg} corridor corridor refined upper promenade paving'];a=np.empty(len(obj.data.vertices)*3,dtype=np.float32);obj.data.vertices.foreach_get('co',a);V=a.reshape(-1,31,3)
  active=[]
  for q in selected:
   lo,hi=sorted(q['edgeOffsets']);mask=(V[:,:,:2]@q['normal']>lo)&(V[:,:,:2]@q['normal']<hi)
   if mask.any():
    indices=np.where(mask.any(1))[0];assert indices.max()-indices.min()<14;active.append(q)
  if not active:continue
  obj.data=obj.data.copy()
  for i,old in enumerate(list(obj.data.materials)):
   if old is None or not old.use_nodes:continue
   m=old.copy();m.name=old.name+' CP1288 continuous source stone bands';obj.data.materials[i]=m;N=m.node_tree.nodes;L=m.node_tree.links;geom=N.new('ShaderNodeNewGeometry')
   for q in active:
    lo,hi=sorted(q['edgeOffsets']);ratio=np.asarray(q['relativeLinearRGB']);assert np.all((ratio>.1)&(ratio<.86));dot=N.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=(*q['normal'],0.);L.new(geom.outputs['Position'],dot.inputs[0])
    def ramp(v0,v1,out0,out1):
     x=N.new('ShaderNodeMapRange');x.clamp=True;x.interpolation_type='SMOOTHERSTEP';L.new(dot.outputs['Value'],x.inputs['Value']);x.inputs['From Min'].default_value=v0;x.inputs['From Max'].default_value=v1;x.inputs['To Min'].default_value=out0;x.inputs['To Max'].default_value=out1;return x.outputs['Result']
    mask=N.new('ShaderNodeMath');mask.operation='MULTIPLY';L.new(ramp(lo-.01,lo+.01,0,1),mask.inputs[0]);L.new(ramp(hi-.01,hi+.01,1,0),mask.inputs[1])
    for p in [x for x in N if x.type=='BSDF_PRINCIPLED']:
     target=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[2].default_value=(*ratio,1.);L.new(mask.outputs[0],mix.inputs[0])
     if target.is_linked:L.new(target.links[0].from_socket,mix.inputs[1])
     else:mix.inputs[1].default_value=target.default_value
     L.new(mix.outputs[0],target)
   changes.append(dict(region=reg,materialCopy=m.name,bandIndices=[q['index'] for q in active]))
 assert changes and set(z for q in changes for z in q['bandIndices'])=={q['index'] for q in selected}
 return dict(newMaterialBandCount=8,retainedPriorBandIndex=skip,materialChanges=changes,physicalGeometryUnchanged=True,lightsUnchanged=True,limits='Eight training-derived physically coherent dark stone masks, earlier CP1287 band retained, all native texture/PBR variation preserved; no direct source atlas or crowd ghosts.')
