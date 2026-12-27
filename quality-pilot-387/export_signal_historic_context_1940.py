"""Recover compact 959 historical architecture set, preserving exact mesh and texture data.
Owner-only source .blend verified prior. Original selected visible landmark components,
not generic hidden old boxes. Store original mapped footprint hulls for duplicate proxy removal.
"""
import bpy,numpy as np,json,re,hashlib
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import convex_hull_2d
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-recovered-historic-context-1939';P=Path.cwd()/'restore/historic959/quality-pilot-959-composed-WIP.blend'
ids=['178408827','178408821','178408816','178407325','178407318','178405875','178405874','178405872','177998986','177998982','177995050','177993356','177931019','177930855','1196704498','1196704497','1196704496','442978949']
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(P),link=False)as(f,b):
 names=[n for n in f.objects if any(n.startswith('landmark '+i+' part ') or n=='solid building '+i or n=='solid north context '+i for i in ids)]
 print('selected objects to inspect',len(names),flush=True);b.objects=names
s=bpy.context.scene;root=bpy.data.collections.new('1940 recovered north context exact visible');s.collection.children.link(root)
for o in b.objects:
 if o:root.objects.link(o)
bpy.context.view_layer.update()
def xyz(v):return [float(v.x),float(v.z),float(-v.y)]
rep={'limits':'Selective recovery from earlier exact 959 composed physical scene. Visible old landmark components only, original generic proxy footprint hulls retained as duplicate matching evidence. Earlier geometry not proof of current route quality. Packed images private.','groups':{},'materials':{}}
for i in ids:
 name='solid north context '+i if i=='442978949'else 'solid building '+i
 body=bpy.data.objects.get(name)
 if body and body.type=='MESH':
  X=np.array([xyz(body.matrix_world@v.co)for v in body.data.vertices]);XZ=np.unique(np.round(X[:,[0,2]],4),axis=0)
  hull=convex_hull_2d([Vector(x)for x in XZ]);foot=XZ[list(hull)].tolist()
 else:foot=[]
 obs=[o for o in root.objects if ((o.name.startswith('landmark '+i+' part ')and not o.hide_render)or (i=='442978949'and o.name==name))and o.type=='MESH']
 rep['groups'][i]={'originalProxyFootprintXZ':foot,'objectNames':[o.name for o in obs],'faceCount':sum(len(o.data.polygons)for o in obs),'actualWorldMeshBounds':None}
 if obs:
  V=np.array([xyz(o.matrix_world@Vector(v))for o in obs for v in o.bound_box]);rep['groups'][i]['actualWorldMeshBounds']=[V.min(0).tolist(),V.max(0).tolist()]
 for o in obs:
  # Retain visible original objects only, rigid meshes and exact matrix.
  for m in o.data.materials:
   if not m or not m.use_nodes or m.name in rep['materials']:continue
   rep['materials'][m.name]={'valueNodes':{n.name:float(n.outputs[0].default_value)for n in m.node_tree.nodes if n.type=='VALUE'},'imageTextures':[{'name':n.image.name,'packed':bool(n.image.packed_file)}for n in m.node_tree.nodes if n.type=='TEX_IMAGE'and n.image]}
keep={n for q in rep['groups'].values()for n in q['objectNames']}
for o in list(root.objects):
 if o.name not in keep:bpy.data.objects.remove(o,do_unlink=True)
for o in root.objects:o.hide_render=False;o.hide_viewport=False;o.hide_set(False)
assert len(root.objects)>300
# Parent transformations from source are retained; all selected earlier meshes were stand-alone.
bad=[o.name for o in root.objects if o.parent and o.parent.name not in keep]
assert not bad,bad
rep['selectedObjectCount']=len(root.objects);rep['selectedFaceCount']=sum(len(o.data.polygons)for o in root.objects if o.type=='MESH');rep['unpackedImages']=[i for m in rep['materials'].values()for i in m['imageTextures']if not i['packed']]
assert not rep['unpackedImages'],rep['unpackedImages']
(O/'export-historic-context-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'recovered-historic-context-1940.blend'));print('selected',rep['selectedObjectCount'],rep['selectedFaceCount'],flush=True)
