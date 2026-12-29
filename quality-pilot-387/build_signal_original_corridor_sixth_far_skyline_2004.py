"""Reversible, depth-varying far skyline context layer. Photo-supported
silhouettes and native training color; incomplete areas transparent. This
is a scenic distant surface, not a fully modeled city block."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(sky=True,facades=True):
 result={}
 if sky:
  world=bpy.context.scene.world;assert world.use_nodes
  changed=0
  for n in world.node_tree.nodes:
   if n.type=='TEX_IMAGE' and n.image and 'original-corridor-dusk-sky-fit-private' in n.image.name:
    n.image=bpy.data.images.load(str(R/'original-corridor-sixth-east-sky-correction-private.png'),check_existing=True);n.image.pack();changed+=1
  assert changed==1;result['sky']=dict(nodesChanged=changed,limits='East-direction source sky corrected only in training-observed angles; previous diffuse world retained.')
 if facades:
  D=json.load(open(R/'original-corridor-sixth-far-skyline-prep-private.json'));assert D['supportedTexels']>5000
  m=bpy.data.meshes.new('2004 source track far skyline ribbon');m.from_pydata(D['vertices'],[],D['faces']);m.update();o=bpy.data.objects.new('2004 sixth scenic far skyline supported ribbons',m);bpy.context.collection.objects.link(o)
  uv=m.uv_layers.new(name='Source fitted far skyline UV');A=np.asarray(D['uv'],np.float32);uv.data.foreach_set('uv',A[[l.vertex_index for l in m.loops]].ravel())
  mat=bpy.data.materials.new('2004 sixth far skyline observed color and alpha');mat.use_nodes=True;N,L=mat.node_tree.nodes,mat.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial')
  T=N.new('ShaderNodeUVMap');T.uv_map=uv.name
  col=N.new('ShaderNodeTexImage');col.image=bpy.data.images.load(str(R/'original-corridor-sixth-far-skyline-atlas-private.jpg'),check_existing=True);col.image.pack();col.extension='CLIP';L.new(T.outputs[0],col.inputs[0])
  mask=N.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(R/'original-corridor-sixth-far-skyline-mask-private.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';mask.image.pack();mask.extension='CLIP';L.new(T.outputs[0],mask.inputs[0])
  E=N.new('ShaderNodeEmission');E.inputs['Strength'].default_value=1.0;L.new(col.outputs['Color'],E.inputs[0]);transparent=N.new('ShaderNodeBsdfTransparent');M=N.new('ShaderNodeMixShader');L.new(mask.outputs['Color'],M.inputs[0]);L.new(transparent.outputs[0],M.inputs[1]);L.new(E.outputs[0],M.inputs[2]);L.new(M.outputs[0],O.inputs['Surface']);m.materials.append(mat);o.visible_shadow=False
  result['scenic']=dict(faceCount=len(D['faces']),qualifiedTrackCount=D['qualifiedTrackCount'],rangeBins=D['rangeBins'],supportedTexels=D['supportedTexels'],silhouetteSupportedTexels=D['silhouetteSupportedTexels'],fallbackMedianColorTexels=D['fallbackMedianColorTexels'],limits=D['limits'])
 return result
