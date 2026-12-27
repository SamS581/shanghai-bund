"""Export selected physical hotel facade geometry and existing native
atlas coverage. Data private where world coordinates or original photo
derivatives are involved. Planar physical surface transfer candidate."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;obs=[o for o in s.objects if o.name.startswith(('1759 Oriental Hotel native geometry','1760 fixed supported hotel wall'))]
out={};public={}
for o in obs:
 me=o.data;v=np.array([o.matrix_world@a.co for a in me.vertices],float);polys=[]
 for f in me.polygons:
  no=(o.matrix_world.to_3x3().inverted().transposed()@f.normal).normalized();polys.append({'indices':list(f.vertices),'materialIndex':f.material_index,'normal':list(no),'area':f.area})
 materials=[]
 for m in me.materials:
  images=[]
  if m and m.use_nodes:
   for node in m.node_tree.nodes:
    if node.type=='TEX_IMAGE'and node.image:
     q=node.image;images.append({'name':q.name,'size':list(q.size),'packed':bool(q.packed_file)})
  materials.append({'name':m.name if m else None,'images':images})
 uv=None
 if me.uv_layers.active:
  a=np.empty(len(me.loops)*2,np.float32);me.uv_layers.active.data.foreach_get('uv',a);uv=a.reshape(-1,2).tolist()
 out[o.name]={'vertices':v.tolist(),'polygons':polys,'uv':uv,'materials':materials};public[o.name]={'vertices':len(v),'polygons':len(polys),'materials':materials}
 print(o.name,len(v),len(polys),materials,flush=True)
(O/'local-hotel-surfaces-private.json').write_text(json.dumps(out));(O/'local-hotel-surfaces-public.json').write_text(json.dumps({'limits':'Physical hotel wall surface export. Existing material dimensions and packed status only. No visual color validation.','objects':public},indent=2))
