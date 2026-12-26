"""Night-only baked illumination on actual measured HSBC dome cap UV.
Keep underlying PBR material/normal geometry, use source-supported UV
radiance where observed plus explicitly inferred symmetric fallback.
No projected architectural roof fragments, no guessed cap flood power."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/modern-west-night-1187/fixed-cap-1244';o=bpy.data.objects.get('landmark 178407325 part 623 curved measured dome cap');assert o and o.type=='MESH' and len(o.data.materials)>0
o.data=o.data.copy();m=o.data.materials[0].copy();m.name='1245 fixed measured dome illumination';o.data.materials[0]=m;n=m.node_tree.nodes;l=m.node_tree.links;out=next(x for x in n if x.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;uv=n.new('ShaderNodeTexCoord')
def texture(name):
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(p/name),check_existing=True);t.extension='REPEAT';l.new(uv.outputs['UV'],t.inputs[0]);return t
tex=texture('cap-night-completed-lightmap.png');obs=texture('cap-night-observed-rgba.png');em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.90;l.new(tex.outputs['Color'],em.inputs[0])
a=n.new('ShaderNodeMath');a.operation='MULTIPLY_ADD';l.new(obs.outputs['Alpha'],a.inputs[0]);a.inputs[1].default_value=.18;a.inputs[2].default_value=.78;gate=n.new('ShaderNodeValue');gate.name='1245 night cap lightmap enabled';gate.outputs[0].default_value=0.;w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(a.outputs[0],w.inputs[0]);l.new(gate.outputs[0],w.inputs[1]);mix=n.new('ShaderNodeMixShader');l.new(w.outputs[0],mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);gate.outputs[0].default_value=float(m=='night')
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-cap-1245-public.json').write_text(json.dumps({'object':o.name,'material':m.name,'mode':'night only','sourceSupportedBlendMax':.96,'inferredBlend':.78,'limits':'Fixed UV on measured dome material, original PBR geometry/normal retained. Symmetric unsupported illumination inferred, not actual luminaire survey. Source-color texture only from training photos. Actual check required.'},indent=2));print('1245 fixed cap lightmap enabled',flush=True)
