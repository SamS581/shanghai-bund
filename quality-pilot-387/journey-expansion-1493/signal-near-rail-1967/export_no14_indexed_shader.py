"""Exact indexed shader socket and world coordinates, no scene mutation."""
import bpy,json
from pathlib import Path
P=Path.cwd();assert 'integrated-static-cache' in bpy.data.filepath
def val(v):
 try:return list(v)
 except TypeError:return v if isinstance(v,(int,float,str,bool)) else None
out={}
for m in bpy.data.materials:
 if not m.name.startswith('700 ')or not m.use_nodes:continue
 if not any(n.type=='TEX_IMAGE'and n.image and n.image.name=='inferred-dusk-transfer-712-rgba.png'for n in m.node_tree.nodes):continue
 nodes=[]
 for n in m.node_tree.nodes:
  nodes.append(dict(name=n.name,type=n.type,operation=getattr(n,'operation',None),inputs=[dict(index=i,name=q.name,identifier=q.identifier,value=val(q.default_value)if hasattr(q,'default_value')else None,linked=q.is_linked)for i,q in enumerate(n.inputs)],outputs=[dict(index=i,name=q.name,identifier=q.identifier,value=val(q.default_value)if hasattr(q,'default_value')else None)for i,q in enumerate(n.outputs)]))
 links=[]
 for l in m.node_tree.links:
  links.append(dict(fromNode=l.from_node.name,fromIndex=next(i for i,q in enumerate(l.from_node.outputs)if q==l.from_socket),toNode=l.to_node.name,toIndex=next(i for i,q in enumerate(l.to_node.inputs)if q==l.to_socket)))
 out[m.name]=dict(nodes=nodes,links=links)
(P/'west-no14-indexed-shader-private.json').write_text(json.dumps(out,indent=2));print('exact indexed shaders',list(out),flush=True)
