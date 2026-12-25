"""Apply fixed source-corroborated 1118 dense source-corroborated facades over corrected 1093 solids.
Observed color and bounded inferred material-only gap completion are separately
qualified in bake report. Dusk-only reversible overlay, no roof/footprint edits.
Compose after 1102 native projector; compare identical geometry base."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/joint-bank-1091';d=p/'facade-atlas-1118';r=json.load(open(d/'report-1105-private.json'));G=json.load(open(p.parent/'actual-north-context-1029-private.json'));C=json.load(open(p/'geometry-1091-private.json'));created=[]
for q in r['faces']:
 i=q['objectId'];P=np.asarray(q['cornersWorld'],dtype='f4');cent=np.asarray(C.get(str(i),G[i])['V']).mean(0);N=np.cross(P[1]-P[0],P[3]-P[0]);N/=np.linalg.norm(N);N*=1 if np.dot(P.mean(0)-cent,N)>0 else -1;P+=N*.025
 name='1119 native material '+str(i)+':'+str(q['face']);me=bpy.data.meshes.new(name);me.from_pydata((P[:,[0,2,1]]*[1,-1,1]).tolist(),[],[(0,1,2,3)]);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);created.append(o);o.visible_shadow=False
 uv=me.uv_layers.new(name='1119 rectified UV');uvs=[(0,0),(1,0),(1,1),(0,1)]
 for k,l in enumerate(me.loops):uv.data[k].uv=uvs[l.vertex_index]
 m=bpy.data.materials.new(name);m.use_nodes=True;me.materials.append(m);n=m.node_tree.nodes;l=m.node_tree.links;n.clear();tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/q['texture']),check_existing=True);tex.extension='CLIP';t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;l.new(t.outputs[0],tex.inputs[0]);emit=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],emit.inputs[0]);transparent=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');a=n.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=.94;l.new(tex.outputs['Alpha'],a.inputs[0]);l.new(a.outputs[0],mix.inputs[0]);l.new(transparent.outputs[0],mix.inputs[1]);l.new(emit.outputs[0],mix.inputs[2]);output=n.new('ShaderNodeOutputMaterial');l.new(mix.outputs[0],output.inputs['Surface'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o in created:o.hide_render=mode!='dusk';o.hide_viewport=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1119-public.json').write_text(json.dumps({'overlayFaces':len(created),'denseQualifiedTexels':r['denseQualifiedTexels'],'densePreviouslyLowAlphaTexels':r['densePreviouslyLowAlphaTexels'],'mode':'dusk only','limits':'Exact quad surface overlay. Source texture plus bounded inferred same-surface completion, not surveyed details. Actual render comparison required.'},indent=2));print('1119 atlas surfaces',len(created),flush=True)
