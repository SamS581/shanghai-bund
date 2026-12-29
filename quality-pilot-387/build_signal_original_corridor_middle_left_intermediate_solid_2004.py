"""Optional grounded intermediary physical candidate, with explicit inferred depth.
Only the source-marked coherent photographic front is textured. The walls and
unseen roof are plain subdued materials, not claimed surveyed hidden geometry.
"""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def linear(x):return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
def build():
 D=json.loads((R/'original-corridor-middle-left-intermediate-solid-anchor-prep-private.json').read_text());assert all(q['selectedForActualTest'] for q in D)
 for q in D:
  V=np.asarray(q['vertices']);V=np.concatenate([V,V+np.asarray(q['backVector'])]);name='2004 middle left physical intermediary '+q['name'];mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]);mesh.update();ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob);U=mesh.uv_layers.new(name='Measured front rectified source coordinates');uv=[(0,0),(1,0),(1,1),(0,1)]
  for l in mesh.polygons[0].loop_indices:U.data[l].uv=uv[mesh.loops[l].vertex_index]
  front=bpy.data.materials.new(name+' source front');front.use_nodes=True;N,L=front.node_tree.nodes,front.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial');T=N.new('ShaderNodeUVMap');T.uv_map=U.name;I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/q['anchorTexture']),check_existing=True);I.image.pack();I.extension='EXTEND';L.new(T.outputs[0],I.inputs[0]);E=N.new('ShaderNodeEmission');L.new(I.outputs['Color'],E.inputs[0]);L.new(E.outputs[0],O.inputs['Surface']);mesh.materials.append(front)
  backing=bpy.data.materials.new(name+' inferred building backing');backing.use_nodes=True;N,L=backing.node_tree.nodes,backing.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial');E=N.new('ShaderNodeEmission');E.inputs[0].default_value=(*[linear(.68*x)for x in q['backColorEncoded']],1.);L.new(E.outputs[0],O.inputs['Surface']);mesh.materials.append(backing)
  for poly in mesh.polygons[1:]:poly.material_index=1
  ob.visible_shadow=False
 bpy.context.view_layer.update();return dict(physicalObjects=len(D),roofCorners=4,opaqueFaces=len(D)*6,textureSource='coherent training-only rectification',limits='Measured front roof line and inferred ground closure, shallow side and roof backing; no complete surveyed building footprint, no day/night, no actual acceptance yet.')
