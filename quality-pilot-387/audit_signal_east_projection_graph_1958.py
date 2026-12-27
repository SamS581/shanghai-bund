"""Inspect actual active east-facing projection materials and participating object geometry;
no editing, no embedded source textures in public report."""
import bpy,json,collections,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-skyline-audit-1957';s=bpy.context.scene;res={}
for m in bpy.data.materials:
 if not m.use_nodes or not m.name.startswith('1672 projected 407 east dusk'):continue
 n=m.node_tree.nodes;l=m.node_tree.links
 arr=[]
 for a in n:
  x={'name':a.name,'type':a.type,'label':a.label}
  if a.type=='TEX_IMAGE':x['imageName']=a.image.name if a.image else None
  if a.type=='GROUP':x['groupName']=a.node_tree.name if a.node_tree else None
  inp={}
  for z in a.inputs:
   if z.is_linked:inp[z.name]={'source':z.links[0].from_node.name,'socket':z.links[0].from_socket.name}
   elif hasattr(z,'default_value'):
    v=z.default_value
    try:inp[z.name]=[float(q)for q in v]
    except TypeError:
     try:inp[z.name]=float(v)
     except:pass
  x['inputs']=inp;arr.append(x)
 res[m.name]={'users':m.users,'nodes':arr,'outputLinks':[{'node':z.from_node.name,'from':z.from_socket.name,'to':z.to_node.name,'socket':z.to_socket.name}for z in l if z.to_node.type=='OUTPUT_MATERIAL']}
faces=[]
for o in s.objects:
 if o.hide_render or o.type!='MESH':continue
 ma=[x.name for x in o.data.materials if x]
 if any(m.startswith('1672 projected 407 east dusk')for m in ma):
  V=np.array([tuple(o.matrix_world@Vector(x))for x in o.bound_box]);faces.append({'name':o.name,'materials':ma,'boundsWorld':[V.min(0).tolist(),V.max(0).tolist()],'polygons':len(o.data.polygons)})
(O/'east-projection-material-graph-public.json').write_text(json.dumps({'limits':'Actual material graph metadata only; source texture bytes are not included.','materials':res,'objects':faces},indent=2));print('materials',len(res),'objects',len(faces));print([(k,v['outputLinks'])for k,v in res.items()])
