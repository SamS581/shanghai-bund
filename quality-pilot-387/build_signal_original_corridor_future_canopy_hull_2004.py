"""Porous, source-colored bounded distant canopy volume supplement behind
the reusable detailed proxy trees. Surface closure is inferred within a
strict distance of independently corroborated source cells. Not a scan of
individual leaves or a photograph pasted into the view."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=np.load(R/'original-corridor-future-canopy-hull-private.npz');M=json.load(open(R/'original-corridor-future-canopy-hull-metrics-private.json'));V=D['world'];F=D['faces'];assert M['maximumInferredNearestSourceDistanceM']<1.20
 mesh=bpy.data.meshes.new('2004 future bounded source canopy envelope');mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update();o=bpy.data.objects.new(mesh.name,mesh);bpy.context.collection.objects.link(o)
 srgb=D['color'].astype(float)/255;rgb=np.clip(np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)*1.7,.002,.60)
 at=mesh.color_attributes.new(name='Source corroborated distant foliage palette',type='FLOAT_COLOR',domain='POINT');at.data.foreach_set('color',np.c_[rgb,np.ones(len(V))].astype(np.float32).ravel())
 m=bpy.data.materials.new('2004 future porous physically shaded foliage closure');m.use_nodes=True;nt=m.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');p.inputs['Roughness'].default_value=.82;vc=N.new('ShaderNodeVertexColor');vc.layer_name=at.name;L.new(vc.outputs['Color'],p.inputs['Base Color']);L.new(vc.outputs['Color'],p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.05
 G=N.new('ShaderNodeNewGeometry');tex=N.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=7.;tex.inputs['Detail'].default_value=3.5;L.new(G.outputs['Position'],tex.inputs['Vector']);a=N.new('ShaderNodeMath');a.operation='GREATER_THAN';a.inputs[1].default_value=.46;L.new(tex.outputs['Fac'],a.inputs[0]);L.new(a.outputs[0],p.inputs['Alpha'])
 bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.38;bump.inputs['Distance'].default_value=.055;L.new(tex.outputs['Fac'],bump.inputs['Height']);L.new(bump.outputs['Normal'],p.inputs['Normal']);mesh.materials.append(m)
 for poly in mesh.polygons:poly.use_smooth=True
 bpy.context.view_layer.update();return dict(hull=M,porous=True,limits='Distant source-informed canopy infill with bounded closure. No exact branches or foliage interiors; actual render comparison required.')
