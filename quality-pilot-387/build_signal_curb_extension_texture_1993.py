"""Conservative source color on corrected curb extension. Direct observed
dusk appearance only inside supported pixels; scan maintains fine stone.
In day/night direct dusk must be disabled, broad variation remains inferred."""
import bpy,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';g=np.load(O/'curb-extension-visibility-refined-private.npz');o=bpy.context.scene.objects['1992 source-informed lower plaza curb extension'];me=o.data
P=np.array([o.matrix_world@v.co for v in me.vertices]);x=P[:,0];z=-P[:,1];H,W=g['gridX'].shape;loX=g['gridX'].min();loZ=g['gridZ'].min();sp=float(g['spacing']);co=np.c_[((x-loX)/sp+.5)/W,1-((z-loZ)/sp+.5)/H]
uv=me.uv_layers.new(name='1993 corrected extension source atlas')
for i,l in enumerate(me.loops):uv.data[i].uv=co[l.vertex_index]
m=o.data.materials[0];n=m.node_tree.nodes;L=m.node_tree.links;uvn=n.new('ShaderNodeUVMap');uvn.uv_map=uv.name
broad=n['Source-inspired broad variation'];broad.image=bpy.data.images.load(str(O/'curb-extension-broad-modulation-private.png'));broad.image.colorspace_settings.name='Non-Color';L.new(uvn.outputs[0],broad.inputs['Vector'])
# Preserve physical scan and existing overlap fade. Only insert dusk appearance
# between the Principled and the existing overlap shader.
bs=next(v for v in n if v.type=='BSDF_PRINCIPLED');out=next(v for v in n if v.type=='OUTPUT_MATERIAL');fade=out.inputs['Surface'].links[0].from_node
t=n.new('ShaderNodeTexImage');t.name='1993 extension observed dusk only';t.image=bpy.data.images.load(str(O/'curb-extension-soft-observed-private.png'));t.extension='CLIP';L.new(uvn.outputs[0],t.inputs['Vector']);em=n.new('ShaderNodeEmission');L.new(t.outputs[0],em.inputs[0]);a=n.new('ShaderNodeMath');a.name='1993 extension dusk photo mix';a.operation='MULTIPLY';L.new(t.outputs['Alpha'],a.inputs[0]);a.inputs[1].default_value=.32;mix=n.new('ShaderNodeMixShader');L.new(a.outputs[0],mix.inputs[0]);L.new(bs.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],fade.inputs[2])
(O/'curb-extension-texture-build-public.json').write_text(json.dumps({'limits':'Corrected existing-elevation curb extension; softly blended source consensus on exact current terrain, unknown areas physically shaded CC0 scan. Broad color extrapolation inferred. Direct dusk mix disabled for day/night. No new geometry.','duskPhotoMix':.32,'textureDimensions':[W,H],'sourceScan':'https://polyhaven.com/a/pavement_01'},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-curb-texture-1993-trial.blend'))
