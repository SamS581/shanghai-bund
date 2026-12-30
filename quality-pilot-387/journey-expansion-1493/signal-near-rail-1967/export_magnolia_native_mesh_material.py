"""Read-only exact native named tower mesh, UVs, source material graph,
and packed owner-only photo image data export. No mutation/render."""
import bpy,json,hashlib
from pathlib import Path
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache'in bpy.data.filepath;o=bpy.data.objects['solid north context 442978949'];m=o.data;V=[list(o.matrix_world@v.co)for v in m.vertices];faces=[]
for f in m.polygons:
 faces.append(dict(index=f.index,vertices=list(f.vertices),loops=list(f.loop_indices),material=f.material_index,normal=list(o.matrix_world.to_3x3()@f.normal),uv={u.name:[list(u.data[i].uv)for i in f.loop_indices]for u in m.uv_layers}))
materials=[];images={}
for mat in m.materials:
 nodes=[]
 if mat.use_nodes:
  for n in mat.node_tree.nodes:
   ins=[]
   for i,a in enumerate(n.inputs):
    if not hasattr(a,'default_value'):v=None
    else:
     x=a.default_value
     try:v=list(x)
     except TypeError:v=x if isinstance(x,(int,float,str,bool))else None
    ins.append(dict(index=i,name=a.name,value=v))
   q=dict(name=n.name,type=n.type,inputs=ins)
   if n.type=='TEX_IMAGE'and n.image:
    im=n.image;q.update(image=im.name,interpolation=n.interpolation,extension=n.extension)
    if im.packed_file and im.name not in images:
     data=bytes(im.packed_file.data);name='magnolia-native-export-'+im.name;assert '/'not in name;(P/name).write_bytes(data);images[im.name]=dict(file=name,size=list(im.size),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),colorSpace=im.colorspace_settings.name)
   if n.type=='UVMAP':q['uvMap']=n.uv_map
   if n.type in ('MATH','VECT_MATH'):q['operation']=n.operation
   if n.type=='MIX_RGB':q['blend']=n.blend_type
   nodes.append(q)
  links=[dict(fromNode=l.from_node.name,fromSocket=l.from_socket.name,toNode=l.to_node.name,toSocket=l.to_socket.name,toIndex=list(l.to_node.inputs).index(l.to_socket))for l in mat.node_tree.links]
 else:links=[]
 materials.append(dict(name=mat.name,nodes=nodes,links=links))
(P/'magnolia-native-exact-mesh-material-private.json').write_text(json.dumps(dict(name=o.name,vertices=V,faces=faces,materials=materials,packedImages=images,limits='Exact static native selected object export. Existing photo derivative images owner-only; no public publication or scene mutation.'),indent=2));print('vertices',len(V),'faces',len(faces),'images',[(k,v['size'])for k,v in images.items()],flush=True)
