"""Cache-only exact native six seat surfaces and adjacent skirt, no changes."""
import bpy,json
from pathlib import Path
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
names=['2004 third low planting seat '+x for x in ('source-backed front','rear','broad stone top','cap edge','plinth')]+['2004 third corridor corridor refined retaining skirt inferred']
out=[]
for name in names:
 o=bpy.data.objects[name];assert o.type=='MESH';m=o.data
 mats=[]
 for mat in m.materials:
  if not mat:mats.append(None);continue
  rec={'name':mat.name,'nodes':[]}
  if mat.use_nodes:
   for n in mat.node_tree.nodes:
    a={'type':n.type,'name':n.name}
    if n.type=='TEX_IMAGE' and n.image:a.update(image=n.image.name,size=list(n.image.size),packed=bool(n.image.packed_file))
    rec['nodes'].append(a)
  mats.append(rec)
 out.append(dict(name=name,mesh=m.name,vertices=[list(o.matrix_world@v.co)for v in m.vertices],faces=[list(f.vertices)for f in m.polygons],faceMaterial=[f.material_index for f in m.polygons],material=mats,uv=[{'name':a.name,'data':[list(d.uv)for d in a.data]}for a in m.uv_layers],hideRender=o.hide_render))
(P/'nearfield-seat-wall-exact-native-meshes-private.json').write_text(json.dumps({'objects':out,'limits':'Exact cache mesh XYZ/UV/material identity; no extraction of source images, no scene mutation or actual render.'},separators=(',',':')));print([(x['name'],len(x['vertices']),len(x['faces']))for x in out])
