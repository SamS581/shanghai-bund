"""Repair the prior far-city projection cutoff applied to close west façades.
Independent exact mesh visibility + actual source alpha retained. Near source
projection is mode-dependent, not viewer-dependent; keep other modes unchanged.
Only the two owner west source-role views are used; validation colors excluded."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';raw=(p/'physical_projection_404.py').read_text();funcs=raw[raw.index('def scalar'):raw.index('groups={mode:')]
old="ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID"
new="idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID"
assert old in funcs and "xyz[2],140." in funcs
funcs=funcs.replace(old,new).replace("xyz[2],140.","xyz[2],18.").replace("scalar(n,l,'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02))","scalar(n,l,'MAXIMUM',1.2,scalar(n,l,'MULTIPLY',distance,.025))").replace("distance,1200.","distance,180.")
exec(compile(funcs,'near_visibility_projector','exec'))
rows0=json.load(open(p/'measurement-gates-411/west-manifest.json'))['sources'];D=p/'private-west-day-sources-457';rows1=json.load(open(D/'manifest.json'))['sources'];assert len(rows0)==7 and len(rows1)==2 and all(r['role']=='source' for r in rows1)
assert json.load(open(D/'visibility-report.json'))['objectNames']==json.load(open(p/'physical-sources-406-west/visibility-report.json'))['objectNames']
groups={'dusk':make_group('west-dusk-near-458',rows0),'day':make_group('west-day-near-458',rows1)}
def append_group(ma,mode,fac,toggle=False):
 n=ma.node_tree.nodes;l=ma.node_tree.links;output=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=output.inputs['Surface'].links[0].from_socket
 q=n.new('ShaderNodeGroup');q.node_tree=groups[mode];q.name='Near west observed '+mode+' 458';em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],fac)
 if toggle:
  val=n.new('ShaderNodeValue');val.name='Near west '+mode+' toggle 458';val.outputs[0].default_value=0.;w=scalar(n,l,'MULTIPLY',w,val.outputs[0])
 mix0=n.new('ShaderNodeMixShader');l.new(w,mix0.inputs[0]);l.new(base,mix0.inputs[1]);l.new(em.outputs[0],mix0.inputs[2]);l.new(mix0.outputs[0],output.inputs['Surface'])
shellD=shellDay=detail=0
for ma in bpy.data.materials:
 if not ma.use_nodes:continue
 if ma.name.startswith('407 west dusk '):
  for n in ma.node_tree.nodes:
   if n.type=='GROUP' and n.node_tree and 'Observed radiance' in n.outputs and 'Supported weight' in n.outputs:n.node_tree=groups['dusk'];shellD+=1
 elif ma.name.startswith('407 west day '):append_group(ma,'day',.86);shellDay+=1
 elif ma.name.startswith('landmark '):
  # Bounded mix on already more detailed historic assets; independent tests
  # decide whether to keep, not a universal claim of improved appearance.
  append_group(ma,'dusk',.48,True);append_group(ma,'day',.68,True);detail+=1
print(shellD,shellDay,detail,flush=True)
assert shellD>0 and shellDay>0 and detail>0
rep={'oldWestMinForwardDepthM':140,'repairedWestMinForwardDepthM':18,'duskPublicSourceViews':len(rows0),'dayOwnerTrainingSourceViews':len(rows1),'duskWestShellMaterials':shellD,'dayWestShellMaterials':shellDay,'historicMaterialModeToggles':detail,'limits':'Source exact authored-geometry visibility, actual image alpha and near-depth threshold. Depth truth and original historic façade geometry remain approximate. Validate before adopting.'};(p/'near-west-458-report.json').write_text(json.dumps(rep,indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-484-integrated-west-candidate.blend'))
