"""Optional bounded calibrated middle-route facade candidate. Four source-supported
fixed vertical front planes. Prior modeled scene retained; optional grid alpha
suppression applies only to matching marked training polygons. No side/roof
geometry, day/night or actual-render quality claim.
"""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(names=None,replaceGrid=False):
 D=json.load(open(R/'original-corridor-middle-tower-face-prep-private.json'));D=[q for q in D if q['selected'] and (names is None or q['name'] in names)];assert D
 # Independent measured front planes are separate optional objects. Only
 # suppress corresponding experimental grid polygons when all prepared
 # faces are requested and that grid has explicitly been built.
 if replaceGrid:
  assert names is None
  obj=bpy.data.objects.get('2004 middle bounded Pudong source depth grid candidate');assert obj is not None
  mat=obj.data.materials[0];N=mat.node_tree.nodes
  K=next(n for n in N if n.type=='TEX_IMAGE' and 'skyline-anchor-mask' in n.image.name)
  old=K.image;new=bpy.data.images.load(str(R/'original-corridor-middle-pudong-skyline-anchor-tower-hole-mask-private.png'),check_existing=True);new.colorspace_settings.name='Non-Color';new.pack();assert list(new.size)==list(old.size);K.image=new
 for q in D:
  V=np.asarray(q['vertices']);uv=np.asarray(q['uv']);mesh=bpy.data.meshes.new('2004 middle fixed source facade '+q['name']);mesh.from_pydata(V.tolist(),[],[list(range(len(V)))]);mesh.update();o=bpy.data.objects.new(mesh.name,mesh);bpy.context.collection.objects.link(o);U=mesh.uv_layers.new(name='Source tower face coordinates');U.data.foreach_set('uv',uv[[l.vertex_index for l in mesh.loops]].astype(np.float32).ravel())
  m=bpy.data.materials.new('2004 middle source facade '+q['name']);m.use_nodes=True;N,L=m.node_tree.nodes,m.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial');T=N.new('ShaderNodeUVMap');T.uv_map=U.name;I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/q['atlas']),check_existing=True);I.image.pack();I.extension='CLIP';L.new(T.outputs[0],I.inputs[0]);M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/q['mask']),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack();M.extension='CLIP';L.new(T.outputs[0],M.inputs[0]);E=N.new('ShaderNodeEmission');E.inputs['Strength'].default_value=1.;L.new(I.outputs['Color'],E.inputs[0]);tr=N.new('ShaderNodeBsdfTransparent');mix=N.new('ShaderNodeMixShader');L.new(M.outputs['Color'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(E.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],O.inputs['Surface']);mesh.materials.append(m);o.visible_shadow=False
 bpy.context.view_layer.update();return dict(supportedPlanes=len(D),inlierTracks=sum(q['inlierTracks']for q in D),strictColorPixels=sum(q['strictCorroboratedPixels']for q in D),separateAnchorOnlyPixels=sum(q['anchorSilhouettePixels']for q in D),limits='Training-prepared fixed robust facade planes with depth and source appearance; no complete building reconstruction. When explicitly requested, replace only their corresponding experimental grid alpha. Actual wholly withheld view evaluation required.')

