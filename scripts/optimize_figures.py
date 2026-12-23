"""Blender 4.3: decimate each CC0 static figure and reduce its texture maps."""
import bpy,sys,os
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];out,inputs=args[0],args[1:]
os.makedirs(out,exist_ok=True)
for path in inputs:
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=path)
 meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
 assert len(meshes)==1
 o=meshes[0];bpy.context.view_layer.objects.active=o;o.select_set(True)
 original=sum(len(p.vertices)-2 for p in o.data.polygons)
 mod=o.modifiers.new('Visitor LOD','DECIMATE');mod.ratio=min(1,3000/original)
 bpy.ops.object.modifier_apply(modifier=mod.name)
 for mat in o.data.materials:
  if not mat.use_nodes:continue
  shader=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
  if shader is None:continue
  # retain base-color texture, remove costly normal and metallic/roughness maps
  for socket in ['Normal','Metallic','Roughness']:
   for link in list(shader.inputs[socket].links):mat.node_tree.links.remove(link)
  shader.inputs['Metallic'].default_value=0;shader.inputs['Roughness'].default_value=.84
  for node in list(mat.node_tree.nodes):
   if node.type=='TEX_IMAGE' and node.image:
    if any(l.from_node==node and l.to_socket==shader.inputs['Base Color'] for l in mat.node_tree.links):
     w,h=node.image.size;factor=min(1,256/max(w,h));node.image.scale(max(1,int(w*factor)),max(1,int(h*factor)));node.image.pack()
    else:mat.node_tree.nodes.remove(node)
 # export just one model with real metres preserved; Three centers and scales it.
 name=os.path.basename(path)
 bpy.ops.export_scene.gltf(filepath=os.path.join(out,name),export_format='GLB',export_image_format='JPEG',export_jpeg_quality=75,export_apply=True)
 print('OPTIMIZED',name,original,sum(len(p.vertices)-2 for p in o.data.polygons),os.path.getsize(os.path.join(out,name)))
