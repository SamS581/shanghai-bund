"""Experimental fixed depth-varying far city surface. It covers only
source-corroborated and bounded-neighbor triangles; original physical scene
stays as fallback. No moving source material or held-out texture."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'northern-wide-multiview-contiguous-mesh-private.json'));V=np.asarray(D['vertices']);assert len(V)>1000 and len(D['faces'])>1000
 m=bpy.data.meshes.new('2004 north independently supported photographic surfaces');m.from_pydata(V.tolist(),[],D['faces']);m.update();o=bpy.data.objects.new(m.name,m);bpy.context.collection.objects.link(o)
 # Source UV is fixed on each real world-space polygon; not view-dependent projection.
 uv=m.uv_layers.new(name='physical source UV');T=np.asarray(D['uv'])
 for p in m.polygons:
  for li in p.loop_indices:uv.data[li].uv=T[m.loops[li].vertex_index]
 cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};q=cs[D['reference']];assert q['part']=='training'
 tex=bpy.data.images.load(str(R/f"{q['prefix']}-training{q['row']}-private.jpg"),check_existing=True);tex.pack()
 mat=bpy.data.materials.new('2004 supported skyline physical training material dusk');mat.use_nodes=True;nt=mat.node_tree;P=nt.nodes.get('Principled BSDF');U=nt.nodes.new('ShaderNodeUVMap');U.uv_map=uv.name;T=nt.nodes.new('ShaderNodeTexImage');T.image=tex;T.extension='CLIP';nt.links.new(U.outputs['UV'],T.inputs['Vector']);nt.links.new(T.outputs['Color'],P.inputs['Base Color']);P.inputs['Roughness'].default_value=.67;P.inputs['Metallic'].default_value=.04;nt.links.new(T.outputs['Color'],P.inputs['Emission Color']);P.inputs['Emission Strength'].default_value=.20
 m.materials.append(mat)
 return dict(vertices=len(V),faces=len(D['faces']),directCrossSupport=D['retainedMeasured'],boundedInference=D['retainedInferred'],previousMappedContextRetained=True,limits=D['limits'])
