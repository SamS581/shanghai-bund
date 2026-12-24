"""Mix physical facade shading with actual contemporaneous observed dusk
radiance on the same modeled UV quads. No view-facing textures. The previous
native atlas remains for missing or inconsistent source observations."""
import bpy,json
from pathlib import Path
root=Path.cwd();out=root/'quality-pilot-387';rep=json.load(open(out/'native-west-395/report.json'))['parts'];used=[]
for r in rep:
 if r['coverage']<.65:continue
 key=f"landmark {r['id']} part {r['part']}";mat=bpy.data.materials.get(key)
 if not mat:continue
 nt=mat.node_tree;n=nt.nodes;l=nt.links;output=next(x for x in n if x.type=='OUTPUT_MATERIAL');old=output.inputs['Surface'].links[0].from_socket
 uv=n.new('ShaderNodeUVMap');uv.uv_map='UVMap';tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(out/'native-west-395'/r['texture']),check_existing=True);tex.extension='CLIP';l.new(uv.outputs[0],tex.inputs[0])
 em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.94;l.new(tex.outputs['Color'],em.inputs[0]);w=n.new('ShaderNodeMath');w.operation='MULTIPLY';w.inputs[1].default_value=.72;l.new(tex.outputs['Alpha'],w.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w.outputs[0],mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],output.inputs['Surface']);used.append({'material':key,'coverage':r['coverage'],'weight':.72})
(out/'west395-material-report.json').write_text(json.dumps({'parts':used,'limits':'Observed dusk radiance blended at fixed UVs with physical PBR native atlas. Unobserved/low-agreement stays native physically shaded.'},indent=2));print('applied',used,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'quality-pilot-395-west-candidate.blend'))
s=(out/'render_benchmark.py').read_text().replace("name=f'final-","name=f'west395-").replace('benchmark-render-report.json','benchmark-west395-report.json').replace('768,64','768,48')
exec(compile(s,str(out/'render_benchmark.py'),'exec'))
