"""Optional depth/cross-view-gated real native far context atlas, applied to
only the exact existing exported polygon. Dynamic mode gate dusk-only; no
new geometry, no image projection onto the sky. Candidate requires actual
visual comparison; reject any smeared/unsupported face before use."""
import bpy,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';source=os.environ.get('BUND_CONTEXT_ATLAS','1007');assert source in ['998','1007']
base=p/f'longitudinal-context-{source}';r=json.load(open(base/f'manifest-{source}-private.json'))['faces']
assert r
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
rows=[];values=[]
for j,q in enumerate(r):
 ob=bpy.data.objects.get(q['object']);assert ob is not None and ob.type=='MESH';fi=q['faceIndex'];assert 0<=fi<len(ob.data.polygons)
 polygon=ob.data.polygons[fi];old=ob.data.materials[polygon.material_index];assert old and old.use_nodes
 ma=old.copy();ma.name=f'1008 far context native {source} {j:02d}';n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(k for k in n if k.type=='OUTPUT_MATERIAL' and k.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
 geo=n.new('ShaderNodeNewGeometry');delta=n.new('ShaderNodeVectorMath');delta.operation='SUBTRACT';l.new(geo.outputs['Position'],delta.inputs[0]);delta.inputs[1].default_value=world(q['planeOriginM'])
 def dot(axis):
  z=n.new('ShaderNodeVectorMath');z.operation='DOT_PRODUCT';l.new(delta.outputs['Vector'],z.inputs[0]);z.inputs[1].default_value=axis;return z.outputs['Value']
 def math(op,a,b):
  node=n.new('ShaderNodeMath');node.operation=op
  for i,x in enumerate([a,b]):
   if isinstance(x,(int,float)):node.inputs[i].default_value=x
   else:l.new(x,node.inputs[i])
  return node.outputs[0]
 uv=n.new('ShaderNodeCombineXYZ');L,H=q['sizeM'];l.new(math('DIVIDE',dot(world(q['axisWorld'])),L),uv.inputs[0]);l.new(math('DIVIDE',dot(Vector((0,0,1))),H),uv.inputs[1]);im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(q['texture'],check_existing=True);im.extension='CLIP';l.new(uv.outputs[0],im.inputs['Vector'])
 t=n.new('ShaderNodeValue');t.name='1008 captured dusk only';values.append(t)
 mask=math('MULTIPLY',math('MULTIPLY',im.outputs['Alpha'],t.outputs[0]),math('SUBTRACT',1.,geo.outputs['Backfacing']))
 em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs['Color']);mix=n.new('ShaderNodeMixShader');l.new(mask,mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 ob.data.materials.append(ma);polygon.material_index=len(ob.data.materials)-1
 rows.append({'object':ob.name,'faceIndex':fi,'sourceAnchorId':q['sourceAnchorId'],'coverage':q['coverage']})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for t in values:t.outputs[0].default_value=.82 if mode=='dusk' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'longitudinal-context-1008-public.json').write_text(json.dumps({'source':source,'faces':rows,'limits':'Fixed actual mapped polygons and conservative source-only gated photo alpha, unobserved material retained. Dusk only tested as candidate, no final selection.'},indent=2));print('1008 mapped far faces',source,len(rows),flush=True)
