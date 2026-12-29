"""Optional explicit inferred leaf detail on source-supported crown envelope.
Physically shaded leaf proxies and local solid core; prior CC0 tree instances
and source geometry retained. Actual independent comparison required."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=np.load(R/'original-corridor-sixth-canopy-leaf-surface-private.npz');M=json.load(open(R/'original-corridor-sixth-canopy-leaf-surface-metrics-private.json'));core=bpy.data.objects.get('2004 future bounded source canopy envelope');assert core and core.type=='MESH'
 old=core.data.materials[0];mat=old.copy();mat.name='2004 local inferred canopy dark core';N,L=mat.node_tree.nodes,mat.node_tree.links
 for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
  for l in list(p.inputs['Alpha'].links):L.remove(l)
  p.inputs['Alpha'].default_value=1.;p.inputs['Emission Strength'].default_value=.015;p.inputs['Roughness'].default_value=.90
 core.data.materials.append(mat);idx=D['coreFaceIndices'];assert idx.max()<len(core.data.polygons)
 for i in idx:core.data.polygons[int(i)].material_index=len(core.data.materials)-1
 V=D['world'];F=D['faces'];m=bpy.data.meshes.new('2004 inferred canopy explicit broadleaf triangles');m.from_pydata(V.tolist(),[],F.tolist());m.update();o=bpy.data.objects.new(m.name,m);bpy.context.collection.objects.link(o)
 C=np.c_[D['color'],np.ones(len(V),dtype=np.float32)].astype(np.float32);vc=m.color_attributes.new(name='Inferred source-hue foliage',type='FLOAT_COLOR',domain='POINT');vc.data.foreach_set('color',C.ravel())
 mat=bpy.data.materials.new('2004 physically shaded inferred broadleaf');mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.72;p.inputs['Metallic'].default_value=0.;p.inputs['IOR'].default_value=1.42;p.inputs['Subsurface Weight'].default_value=.045;p.inputs['Emission Strength'].default_value=0.;a=N.new('ShaderNodeVertexColor');a.layer_name=vc.name;L.new(a.outputs['Color'],p.inputs['Base Color']);m.materials.append(mat)
 for p in m.polygons:p.use_smooth=True
 bpy.context.view_layer.update()
 return dict(**M,coreMaterialChanged=True,limits='Source-anchored canopy envelope with synthetic individual leaves and inferred diffuse material. Current base and earlier tree instances retained. Not measured species or independently recovered leaf reflectance.')
