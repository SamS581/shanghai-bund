"""Physical bounded substitution of one exact inferred foliage-only layer per
six mature trees with independently supported leaf facet approximations.
Primary CC0 tree instances, remaining two foliage layers, source canopy hull,
shrubs, heritage, actual lamps/geometry retained. No emission.
"""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 A=json.loads((R/'original-corridor-middle-source-leaf-substitution-bvh-audit-private.json').read_text());assert A['qualified'];names=[n for n in A['exactScopedNames']if n.endswith('-2')];assert len(names)==6
 D=np.load(R/'original-corridor-middle-source-leaf-facets-private.npz');V=D['vertices'];F=D['faces'];rgb=D['rgb'];assert len(F)==232512 and len(V)==len(rgb) and np.all(np.isfinite(V))
 for n in names:
  o=bpy.data.objects[n];assert o.instance_type=='COLLECTION' and not o.hide_render;o.hide_render=True;o.hide_set(True)
 mesh=bpy.data.meshes.new('2004 middle measured-cell thin broadleaf facet approximation');mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update();ob=bpy.data.objects.new(mesh.name,mesh);bpy.context.scene.collection.objects.link(ob)
 for p in mesh.polygons:p.use_smooth=True
 c=mesh.color_attributes.new(name='Source reflectance proxy',type='FLOAT_COLOR',domain='POINT');c.data.foreach_set('color',np.c_[rgb,np.ones(len(rgb),np.float32)].astype(np.float32).ravel())
 m=bpy.data.materials.new('2004 middle physically shaded dark warm leaves source proxy');m.use_nodes=True;N,L=m.node_tree.nodes,m.node_tree.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.68;p.inputs['Specular IOR Level'].default_value=.25;p.inputs['Subsurface Weight'].default_value=.025;v=N.new('ShaderNodeVertexColor');v.layer_name=c.name;L.new(v.outputs['Color'],p.inputs['Base Color'])
 t=N.new('ShaderNodeBsdfTranslucent');L.new(v.outputs['Color'],t.inputs['Color']);mix=N.new('ShaderNodeMixShader');mix.inputs[0].default_value=.08;L.new(p.outputs[0],mix.inputs[1]);L.new(t.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],N.get('Material Output').inputs['Surface']);mesh.materials.append(m);bpy.context.view_layer.update()
 return dict(replacedExactInferredLayers=names,sourceCells=8304,modeledLeaves=58128,triangles=len(F),sourceHullsAndPrimaryTreesRetained=True,nonEmissive=True,backscatterFraction=.08,limits='Source-cell physical broadleaf facet approximation, not exact leaves or calibrated albedo. One-for-one replacement, no general vegetation deletion.')
