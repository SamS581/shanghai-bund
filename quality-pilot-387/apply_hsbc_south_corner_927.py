"""Fixed metric photographic stone return, not image-plane retouching.
Apply source-only 926 atlas to the 906 south wall's physical east return,
which used untextured stone, and blend into the existing HSBC front.
No unrelated geometry or lighting is changed."""
import bpy, json
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'hsbc-south-flank-903'
r=json.load(open(d/'corner-926-public.json'))
O=Vector((r['centerXZ'][0],-r['centerXZ'][1],0.))
E=Vector((r['frontNormalXZ'][0],-r['frontNormalXZ'][1],0.))
T=Vector((r['frontAxisXZ'][0],-r['frontAxisXZ'][1],0.))
lo,hi=r['alongRangeM'];bottom,top=r['heightRangeM']
image=bpy.data.images.load(str(d/'dusk-front-corner-926-rgba.png'),check_existing=True)
changed=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not (ma.name.startswith(('906 stone','906 limestone trim','840 fixed flank landmark 178407325 part '))):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links
 out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket
 def math(op,a,b=0.):
  q=n.new('ShaderNodeMath');q.operation=op
  for i,v in enumerate((a,b)):
   if isinstance(v,(float,int)):q.inputs[i].default_value=float(v)
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def dot(x,v):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(x,q.inputs[0]);q.inputs[1].default_value=v;return q.outputs['Value']
 geo=n.new('ShaderNodeNewGeometry');q=n.new('ShaderNodeVectorMath');q.operation='SUBTRACT';l.new(geo.outputs['Position'],q.inputs[0]);q.inputs[1].default_value=O
 along=dot(q.outputs[0],T);depth=dot(q.outputs[0],E)
 z=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],z.inputs[0])
 uv=n.new('ShaderNodeCombineXYZ');l.new(math('DIVIDE',math('SUBTRACT',along,lo),hi-lo),uv.inputs[0]);l.new(math('DIVIDE',math('SUBTRACT',z.outputs['Z'],bottom),top-bottom),uv.inputs[1])
 tx=n.new('ShaderNodeTexImage');tx.image=image;tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0])
 facing=math('GREATER_THAN',math('ABSOLUTE',dot(geo.outputs['True Normal'],E)),.70)
 front=math('MULTIPLY',math('GREATER_THAN',depth,-.85),math('LESS_THAN',depth,.85))
 blend=math('MINIMUM',1.,math('MAXIMUM',0.,math('DIVIDE',math('SUBTRACT',hi,along),.9)))
 mode=n.new('ShaderNodeValue');mode.name='927 corner native dusk';mode.outputs[0].default_value=0.
 w=math('MULTIPLY',math('MULTIPLY',math('MULTIPLY',tx.outputs['Alpha'],facing),front),math('MULTIPLY',mode.outputs[0],blend))
 em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0])
 mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 changed.append(ma.name)
assert any(n.startswith('906 stone') for n in changed)
assert any(n.startswith('840 fixed flank') for n in changed)
print('927 corner materials',changed,flush=True)
