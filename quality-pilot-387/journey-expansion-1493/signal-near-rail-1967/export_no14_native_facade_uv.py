"""Exact owner-only No.14 detailed front/crown source UVs and dusk shader images.
No scene mutations, no render; no user image/public asset upload."""
import bpy,json,re
from pathlib import Path
P=Path.cwd();assert 'integrated-static-cache' in bpy.data.filepath
names=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.name.startswith('landmark 178405872 part 700')]
out=[];materials={};images={}
def val(v):
 try:return list(v)
 except TypeError:return v if isinstance(v,(str,int,float,bool)) else None
for o in names:
 m=o.data
 out.append(dict(name=o.name,vertices=[list(o.matrix_world@v.co)for v in m.vertices],faces=[list(p.vertices)for p in m.polygons],faceMaterial=[p.material_index for p in m.polygons],materials=[a.name if a else None for a in m.materials],uv=[{'name':x.name,'data':[list(d.uv)for d in x.data]}for x in m.uv_layers]))
 for mat in m.materials:
  if not mat or mat.name in materials:continue
  if not mat.use_nodes:materials[mat.name]=None;continue
  nd=[]
  for n in mat.node_tree.nodes:
   a={'name':n.name,'type':n.type,'label':n.label,'inputs':{x.name:val(x.default_value)for x in n.inputs if hasattr(x,'default_value')},'outputs':{x.name:val(x.default_value)for x in n.outputs if hasattr(x,'default_value')}}
   if n.type=='TEX_IMAGE' and n.image:
    im=n.image;a.update(image=im.name,size=list(im.size),colorSpace=im.colorspace_settings.name,packed=bool(im.packed_file),extension=n.extension)
    if im.packed_file and im.name not in images and any(k in im.name for k in ('dusk','front-clean')):
     file='no14-prior-'+re.sub(r'[^A-Za-z0-9_.-]','_',im.name);(P/file).write_bytes(im.packed_file.data);images[im.name]=file
   if n.type=='VALTORGB':a['ramp']=[{'position':e.position,'color':list(e.color)}for e in n.color_ramp.elements]
   if n.type=='MIX_RGB':a['blendType']=n.blend_type
   nd.append(a)
  materials[mat.name]={'nodes':nd,'links':[{'from':l.from_node.name,'out':l.from_socket.name,'to':l.to_node.name,'in':l.to_socket.name}for l in mat.node_tree.links]}
(P/'west-no14-native-detailed-facade-uv-private.json').write_text(json.dumps(dict(objects=out,materials=materials,images=images),separators=(',',':')))
print('objects',len(out),'materials',len(materials),'packed',images,flush=True)
