"""Apply separately registered real daylight photography to authored upper
architecture, exact source-view range and object identity gate. Preserve
dusk/night and use independently photographed clock dials, no sky projection."""
import bpy,json
from pathlib import Path
import numpy as np
p=Path.cwd()/'quality-pilot-387';d=p/'customs-hsbc-day-610';src=(p/'physical_projection_404.py').read_text();s=src[src.index('def scalar'):src.index('groups={mode:')]
old="ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID";new="idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID"
assert old in s;s=s.replace(old,new).replace("xyz[2],140.","xyz[2],15.").replace("scalar(n,l,'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02))","scalar(n,l,'MAXIMUM',.8,scalar(n,l,'MULTIPLY',distance,.012))").replace("distance,1200.","distance,180.");exec(compile(s,'day landmark projector','exec'))
rows=json.load(open(d/'manifest.json'))['sources'];vis=json.load(open(d/'visibility-report.json'))
groups={name:make_group('603 true day '+name,[v for v in rows if v['target']==name]) for name in ('customs','hsbc')}
count=0
for name,idx in vis['objectNames'].items():
 o=bpy.data.objects.get(name)
 if o is None or o.hide_render or o.pass_index!=idx or any('part '+str(k)+' ' in name for k in [617,623,626,636,637,643,644]):continue
 group=groups['customs' if name.startswith('landmark 178407318') else 'hsbc']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  mat=ma.copy();mat.name='landmark 603 true day architecture '+name+' '+str(j);o.data.materials[j]=mat;n=mat.node_tree.nodes;l=mat.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=group;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='603 observed day architecture toggle';v.outputs[0].default_value=0.;w=scalar(n,l,'MULTIPLY',q.outputs['Supported weight'],.86);w=scalar(n,l,'MULTIPLY',w,v.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);count+=1
for im in bpy.data.images:
 if 'customs-hsbc-day-610' in im.filepath and not im.packed_file:im.pack()
(d/'scene-report-public.json').write_text(json.dumps({'modifiedMaterials':count,'sourcePhotos':2,'limits':'Exact modeled visibility, approximate registration, day-only emission preserving other modes. Must compare actual translated and reference views; no selection yet.'},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-627-customs-hsbc-lower-day-candidate.blend'))
