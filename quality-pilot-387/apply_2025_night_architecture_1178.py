"""Night-only fixed-source surface radiance on exact authored geometry.
Depth and object identity gates, no viewer-based source switch. 2025 source
was used in candidate and is not its independent appearance benchmark."""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'customs-cc0-night-1165/architecture-1176';src=(p/'physical_projection_404.py').read_text();s=src[src.index('def scalar'):src.index('groups={mode:')];old="ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID";new="idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID";assert old in s
s=s.replace(old,new).replace("xyz[2],140.","xyz[2],15.").replace("scalar(n,l,'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02))","scalar(n,l,'MAXIMUM',.65,scalar(n,l,'MULTIPLY',distance,.008))").replace("distance,1200.","distance,220.");exec(compile(s,'1178 exact night landmark projector','exec'))
rows=json.load(open(d/'manifest.json'))['sources'];vis=json.load(open(d/'visibility-1177-private.json'));enabled=set(os.getenv('BUND_1178_GROUPS','HSBC,Customs,nearNorth').split(','));groups={q['key']:make_group('1178 2025 close night '+q['key'],[q]) for q in rows if q['key'] in enabled and q['actualSourceAlphaAndModeledVisibilityPixels']>200};gates=[];count=0;objs=0
# Copy per distinct original material and target group, keep original pass
# index for all pre-existing exact visibility shaders.
copied={}
for name,info in vis['objectNames'].items():
 o=bpy.data.objects.get(name)
 if not o or o.pass_index!=info['passIndex'] or info['key'] not in groups:continue
 o.data=o.data.copy();oldm=list(o.data.materials);objs+=1
 for j,ma in enumerate(oldm):
  if not ma or not ma.use_nodes:continue
  k=(ma.name,info['key'])
  if k not in copied:
   mat=ma.copy();mat.name='1178 '+info['key']+' '+ma.name;n=mat.node_tree.nodes;l=mat.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=groups[info['key']];em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.86;l.new(q.outputs['Observed radiance'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='1178 real 2025 night activation';v.outputs[0].default_value=0.;gates.append(v);w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.88);w=scalar(n,l,'MULTIPLY',w,v.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);copied[k]=mat
  o.data.materials[j]=copied[k];count+=1
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for v in gates:v.outputs[0].default_value=1. if mode=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
assert count>0
(d/'scene-1178-public.json').write_text(json.dumps({'materialAssignments':count,'uniqueMaterialGraphs':len(copied),'objects':objs,'groups':list(groups),'mode':'night only','limits':'Source-static exact authored geometry visibility and identity; estimated photo alignment, source color fixed on surfaces, no exact night photometry claim. Test on separate whole-photo and translated walking views.'},indent=2));print('1178 actual night source graphs',count,objs,flush=True)
