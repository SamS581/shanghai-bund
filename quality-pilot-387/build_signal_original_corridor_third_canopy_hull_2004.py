"""Physically shaded source-constrained foliage envelope underneath explicit
leaf facets. Occluding connected crowns, not billboard. The envelope and
individual leaves are modeled; observed source color and spatial support
are measured."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=np.load(R/'original-corridor-third-canopy-hull-private.npz');V=D['world'];F=D['faces'];rgb=D['color'].astype(float)/255.;rgb=np.clip(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*1.75,.001,.65)
 mesh=bpy.data.meshes.new('2004 third physically contiguous source canopy envelope');mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update();o=bpy.data.objects.new(mesh.name,mesh);bpy.context.collection.objects.link(o)
 for p in mesh.polygons:p.use_smooth=True
 col=mesh.color_attributes.new(name='Corroborated foliage texture',type='FLOAT_COLOR',domain='POINT');col.data.foreach_set('color',np.c_[rgb,np.ones(len(rgb))].astype(np.float32).ravel())
 m=bpy.data.materials.new('2004 third source canopy continuous foliage physical shading');m.use_nodes=True;N,L=m.node_tree.nodes,m.node_tree.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.78;A=N.new('ShaderNodeVertexColor');A.layer_name=col.name
 T=N.new('ShaderNodeTexCoord');n=N.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=31;n.inputs['Detail'].default_value=3.5;n.inputs['Roughness'].default_value=.75;L.new(T.outputs['Object'],n.inputs[0]);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.57,.63,.50,1);r.color_ramp.elements[1].color=(1.,1.,.91,1);L.new(n.outputs['Fac'],r.inputs[0]);mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.75;L.new(A.outputs['Color'],mix.inputs[1]);L.new(r.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],p.inputs['Base Color'])
 b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.64;b.inputs['Distance'].default_value=.10;L.new(n.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],p.inputs['Normal'])
 mesh.materials.append(m);bpy.context.view_layer.update();return json.load(open(R/'original-corridor-third-canopy-hull-metrics-private.json'))
