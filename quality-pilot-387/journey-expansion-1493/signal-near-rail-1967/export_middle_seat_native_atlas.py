"""Owner-only export of two exact packed seat material images and shader settings;
no scene mutation, no rendering, no public capture derivatives."""
import bpy,json
from pathlib import Path
P=Path.cwd();assert 'integrated-static-cache' in bpy.data.filepath
mat=bpy.data.materials['2004 third low planting seat actual stone'];assert mat.use_nodes
def val(v):
 try:return list(v)
 except TypeError:return v if isinstance(v,(str,int,float,bool)) else None
nodes=[]
for n in mat.node_tree.nodes:
 a={'name':n.name,'type':n.type,'inputs':{x.name:val(x.default_value)for x in n.inputs if hasattr(x,'default_value')},'outputs':{x.name:val(x.default_value)for x in n.outputs if hasattr(x,'default_value')}}
 if n.type=='TEX_IMAGE' and n.image:
  im=n.image;assert im.packed_file
  # Preserve exact packed original bytes, do not rerender to a color-space guess.
  file='native-seat-front-atlas-private.jpg' if im.name.endswith('.jpg') else 'native-seat-front-mask-private.png'
  (P/file).write_bytes(im.packed_file.data);a.update(file=file,image=im.name,colorSpace=im.colorspace_settings.name,extension=n.extension,interpolation=n.interpolation)
 if n.type=='VALTORGB':a['ramp']=[{'position':e.position,'color':list(e.color)}for e in n.color_ramp.elements]
 if n.type=='MIX_RGB':a['blendType']=n.blend_type
 nodes.append(a)
out={'material':mat.name,'nodes':nodes,'links':[{'from':l.from_node.name,'out':l.from_socket.name,'to':l.to_node.name,'in':l.to_socket.name}for l in mat.node_tree.links]}
(P/'native-seat-front-material-private.json').write_text(json.dumps(out,indent=2));print('packed exact exported',[(n['image'],n['file'])for n in nodes if 'image'in n])
