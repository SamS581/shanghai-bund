"""Append exact lower physical plane geometry with actual native dusk texture
plus optional separate CC BY-SA historical-derived dusk fallback.
"""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;records={}
for f in ['9-10','10-11','11-0']:
 q=np.load(R/f'hotel-lower-plane-{f}-private.npz');v=q['physicalWorldVertices'];m=bpy.data.materials.new('1988 dusk lower observation + historical fallback '+f);m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
 obs=n.new('ShaderNodeTexImage');obs.name='Current source only';obs.image=bpy.data.images.load(str(R/f'hotel-lower-dusk-observed-clean-{f}-private.png'));obs.extension='CLIP';hist=n.new('ShaderNodeTexImage');hist.name='Historical inferred appearance';hist.image=bpy.data.images.load(str(R/f'hotel-lower-dusk-inferred-{f}-private.png'));hist.extension='CLIP'
 toggle=n.new('ShaderNodeValue');toggle.name='Historical fallback toggle';toggle.outputs[0].default_value=1.0
 ha=n.new('ShaderNodeMath');ha.operation='MULTIPLY';L.new(hist.outputs['Alpha'],ha.inputs[0]);L.new(toggle.outputs[0],ha.inputs[1])
 # Use color of photograph, not emissive light radiometry; alpha blend
 # preserves exact native source and occluded unmatched area transparency.
 srcalpha=n.new('ShaderNodeMath');srcalpha.operation='MAXIMUM';L.new(obs.outputs['Alpha'],srcalpha.inputs[0]);L.new(ha.outputs[0],srcalpha.inputs[1])
 mix=n.new('ShaderNodeMixRGB');mix.blend_type='MIX';L.new(obs.outputs['Alpha'],mix.inputs[0]);L.new(hist.outputs['Color'],mix.inputs[1]);L.new(obs.outputs['Color'],mix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mix.outputs[0],em.inputs['Color']);tr=n.new('ShaderNodeBsdfTransparent');blend=n.new('ShaderNodeMixShader');L.new(srcalpha.outputs[0],blend.inputs[0]);L.new(tr.outputs[0],blend.inputs[1]);L.new(em.outputs[0],blend.inputs[2]);oN=n.new('ShaderNodeOutputMaterial');L.new(blend.outputs[0],oN.inputs['Surface'])
 me=bpy.data.meshes.new('1988 coherent lower shaft '+f);me.from_pydata(v.tolist(),[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='Native source UV')
 for i,xy in enumerate([(0,0),(1,0),(1,1),(0,1)]):uv.data[i].uv=xy
 me.materials.append(m);o=bpy.data.objects.new('1988 exact physical aligned lower shaft appearance '+f,me);s.collection.objects.link(o);records[f]={'vertices':4,'worldGeometrySHA256':hashlib.sha256(np.array([o.matrix_world@a.co for a in me.vertices],dtype='<f4').tobytes()).hexdigest(),'historicalFallbackIndependentImage':True,'actualSourceIndependentImage':True}
(R/'hotel-lower-dusk-build-public.json').write_text(json.dumps({'limits':'Identical fixed lower geometry, observed current dusk texture plus separate inferred historic photo colors. Fallback toggle is testable; unsupported both remains transparent to physical model.','mode':'dusk','faces':records},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-dusk-lower-hotel-1988-trial.blend'))
