"""Fixed multi-view native training texture on corrected solid north context.
Use 1101 source semantic+foreground+consensus alpha, exact corrected geometry
ID/depth and static source normal/distance weighting. Apply to qualified
north object materials only, preserve originals elsewhere and non-dusk.
Requires 1093/1099/1103 hooks before this script."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016/joint-bank-1091/native-projector-1101';src=json.load(open(p/'north-context-1016/views-1016-private.json'));V=[q for q in src if q['role']=='train'];G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));report=json.load(open(d/'report-1101-public.json'));O=[q for q in report['objects'] if q['eligible']]
manifest=json.load(open(d/'source-manifest-1102-private.json'))
# Reuse actual 404/442 shader operations, 16-bit ID and tighter corrected
# model tolerance. Exact source-camera positions remain invariant to viewer.
s=(p/'physical_projection_404.py').read_text();a=s.index('def scalar');b=s.index('groups={mode:');f=s[a:b];f=f.replace("ID=scalar(n,l,'MULTIPLY',sep.outputs[2],255);sameID","idt=image(n,s['idTexture'],uv,True);ids=n.new('ShaderNodeSeparateColor');l.new(idt.outputs['Color'],ids.inputs[0]);ID=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',ids.outputs[0],255*256),scalar(n,l,'MULTIPLY',ids.outputs[1],255));sameID")
f=f.replace("'MAXIMUM',8.,scalar(n,l,'MULTIPLY',distance,.02)","'MAXIMUM',3.5,scalar(n,l,'MULTIPLY',distance,.0085)")
# Retain fixed best-source fallback for changing window lights, but allow
# consensus group to reach full opacity where source-facing and supported.
exec(compile(f,'1102 native visibility projector implementation','exec'));g=make_group('north-native-1102',manifest);rows=[]
for q in O:
 o=bpy.data.objects[q['object']];assert o.type=='MESH';old=o.data;o.data=old.copy();original=list(o.data.materials);new=[]
 for ma in original:
  if not ma or not ma.use_nodes:new.append(ma);continue
  mc=ma.copy();mc.name='1102 '+str(q['objectId'])+' '+ma.name;found=0
  for n in mc.node_tree.nodes:
   if n.type=='GROUP' and n.node_tree and n.node_tree.name=='403 exact source visibility north-dusk-463':n.node_tree=g;found+=1
  if found==0:new.append(ma)
  else:new.append(mc)
 if any(a!=b for a,b in zip(original,new)):rows.append((o,original,new,q['objectId'],q['validTrainPixels']))
assert len(rows)>5,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o,old,new,_,_ in rows:
  for i,m in enumerate(new if mode=='dusk' else old):o.data.materials[i]=m
  if mode=='dusk':
   for ma in new:
    if ma and ma.use_nodes and ma.name.startswith('1102 '):
     n=ma.node_tree.nodes.get('Northern observed dusk toggle 463')
     if n:n.outputs[0].default_value=1.
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1102-public.json').write_text(json.dumps({'qualifiedObjectMaterials':len(rows),'trainingSources':len(V),'nativeQualifiedPixelsApplied':sum(a[-1] for a in rows),'mode':'dusk corrected geometry and active native projection','limits':'Source pixel cross-view agreement plus actual modeled source visibility only. Actual render required; incomplete unsupported faces retain physical material. Not exact surveyed facade.'},indent=2));print('1102 qualified objects',len(rows),flush=True)
