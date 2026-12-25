"""Project actual high resolution western upper landmark training crops onto
corrected geometry. Separate group per building, exact 16-bit object/depth gate,
mode-specific dusk photo radiance. Day/night fallback retains authored material."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';raw=(p/'physical_projection_404.py').read_text();s=raw[raw.index('def scalar'):raw.index('groups={mode:')]
old="ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID";new="idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID"
assert old in s;s=s.replace(old,new).replace("xyz[2],140.","xyz[2],15.").replace("scalar(n,l,'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02))","scalar(n,l,'MAXIMUM',1.2,scalar(n,l,'MULTIPLY',distance,.025))").replace("distance,1200.","distance,180.");exec(compile(s,'near landmark projector','exec'))
D=p/'west-landmarks-483';rows=json.load(open(D/'manifest.json'))['sources'];vis=json.load(open(D/'visibility-report.json'))
for name,i in vis['objectNames'].items():assert bpy.data.objects[name].pass_index==i
groups={t:make_group('corrected west '+t+' dusk 483',[r for r in rows if r['target']==t]) for t in ['customs','hsbc']};count=0
for ma in bpy.data.materials:
 if not ma.name.startswith('landmark corrected '):continue
 typ=ma.name.split()[2];n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=groups[typ];em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='Corrected west landmark dusk toggle 483';v.outputs[0].default_value=1.;w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.90);w=scalar(n,l,'MULTIPLY',w,v.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);count+=1
rep={'actualNativeTrainingCrops':len(rows),'correctedUpperMaterials':count,'geometryIdObjects':len(vis['objectNames']),'limits':'Dusk native source projection onto metric-corrected upper geometry. Day/night use modeled material and explicit dial light toggle.'};(D/'projection-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-483-corrected-landmarks-candidate.blend'))
