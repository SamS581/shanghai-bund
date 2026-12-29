"""Private cache inventory only, no render or scene mutation."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=np.load(R/'original-corridor-middle-canopy-cells-private.npz');P=D['world'];lo=P.min(0)-3;hi=P.max(0)+3;out=[];materials={}
for o in bpy.context.scene.objects:
 if not any(k in o.name.lower()for k in ('tree','canopy','foliage','leaf','vegetation','shrub','planting')):continue
 if o.type!='MESH' and o.instance_type!='COLLECTION':continue
 a=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);mn=a.min(0);mx=a.max(0)
 if np.any(mx<lo)or np.any(mn>hi):continue
 obj=dict(name=o.name,type=o.type,hiddenRender=o.hide_render,bounds=[mn.tolist(),mx.tolist()],vertices=len(o.data.vertices)if o.type=='MESH' else 0,polygons=len(o.data.polygons)if o.type=='MESH' else 0,materials=[m.name for m in o.data.materials if m]if o.type=='MESH'else [])
 out.append(obj)
 if o.type=='MESH':
  for m in o.data.materials:
   if not m or m.name in materials or not m.use_nodes:continue
   nodes=[]
   for n in m.node_tree.nodes:
    x=dict(name=n.name,type=n.type)
    if n.type=='BSDF_PRINCIPLED':
     x['inputs']={k:list(n.inputs[k].default_value)if k=='Base Color'else float(n.inputs[k].default_value)for k in ('Base Color','Roughness','Metallic','Specular IOR Level','Subsurface Weight','Transmission Weight') if k in n.inputs};x['baseColorSource']=n.inputs['Base Color'].links[0].from_node.name if n.inputs['Base Color'].is_linked else None
    if n.type=='TEX_IMAGE' and n.image:x['imageName']=n.image.name;x['size']=list(n.image.size)
    nodes.append(x)
   materials[m.name]=nodes
(R/'original-corridor-middle-canopy-cache-inventory-private.json').write_text(json.dumps(dict(objects=out,materials=materials,limits='Exact cache inventory, no changes.'),indent=2));print('canopy objects',len(out),'materials',len(materials));print([(q['name'],q['vertices'],q['hiddenRender'])for q in out][:45])
