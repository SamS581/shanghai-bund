"""Test real alternating stripe widths/direction on existing physical paving.
Only replace the old stripe mix's factor in the evidence-supported local
area. Retain actual stone normal/roughness/grain, prior light/dark colors,
geometry and lighting. No photo overlay or inferred pedestrian texture.
Spatial gate fades to unchanged prior pattern at extent. Actual test needed.
"""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'public-day-ground-1146/native-anchor-1149/stripe-1150-public.json'));ma=bpy.data.materials['physically tiled paving tile-08'];n=ma.node_tree.nodes;l=ma.node_tree.links
# Existing first constant-color mix must be the stripe palette. Fail rather
# than modifying an unrelated photo or grain mix.
candidates=[]
for q in n:
 if q.type!='MIX_RGB' or not q.inputs[0].is_linked or q.inputs[1].is_linked or q.inputs[2].is_linked:continue
 a=np.array(q.inputs[1].default_value[:3]);b=np.array(q.inputs[2].default_value[:3]);source=q.inputs[0].links[0].from_node
 if abs(a.mean()-b.mean())>.045 and source.type=='MATH' and source.operation in ('GREATER_THAN','LESS_THAN','COMPARE'):candidates.append(q)
assert len(candidates)==1,[(q.name,q.inputs[0].links[0].from_node.operation) for q in candidates]
mix=candidates[0];old=mix.inputs[0].links[0].from_socket;darkIsFirst=np.mean(mix.inputs[1].default_value[:3])<np.mean(mix.inputs[2].default_value[:3])
def node(op,a,b=None):
 q=n.new('ShaderNodeMath');q.name='1151 '+op;q.operation=op
 for i,v in enumerate((a,b)):
  if v is None:continue
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def smooth(a,lo,hi):
 q=n.new('ShaderNodeMapRange');q.name='1151 smooth boundary';q.clamp=True;q.interpolation_type='SMOOTHSTEP';q.inputs['From Min'].default_value=lo;q.inputs['From Max'].default_value=hi;l.new(a,q.inputs['Value']);return q.outputs['Result']
pos=n.new('ShaderNodeNewGeometry');xyz=n.new('ShaderNodeSeparateXYZ');l.new(pos.outputs['Position'],xyz.inputs[0]);X=xyz.outputs['X'];Z=node('MULTIPLY',xyz.outputs['Y'],-1.);phase=node('SUBTRACT',Z,node('MULTIPLY',X,float(r['selectedSlopeDzDx'])));dark=0.
for b in r['bands']:
 if not b['qualified']:continue
 dist=node('ABSOLUTE',node('SUBTRACT',phase,float(b['centerPhaseZMinusSlopeXM'])));h=float(b['widthM'])/2;d=node('SUBTRACT',1.,smooth(dist,max(.0,h-.022),h+.022));dark=node('MAXIMUM',dark,d)
value=node('SUBTRACT',1.,dark) if darkIsFirst else dark
# x>21 evidence separately checked across 21-23 and 23-25 strips. No
# full 38m tile override: fade 25-26.5m, and return to prior beyond z123.
gate=node('MULTIPLY',smooth(X,7.5,8.5),node('SUBTRACT',1.,smooth(X,25.,26.5)));gate=node('MULTIPLY',gate,smooth(Z,103.35,104.1));gate=node('MULTIPLY',gate,node('SUBTRACT',1.,smooth(Z,122.0,123.0)))
v=n.new('ShaderNodeValue');v.name='1151 enable measured local stripes';v.outputs[0].default_value=0.;gate=node('MULTIPLY',gate,v.outputs[0])
combined=node('ADD',node('MULTIPLY',old,node('SUBTRACT',1.,gate)),node('MULTIPLY',value,gate));l.new(combined,mix.inputs[0])
prev=bpy.app.driver_namespace['apply_selected_923'];modes=os.getenv('BUND_STRIPE_MODES','day,dusk,night').split(',')
def mode(m):
 prev(m);v.outputs[0].default_value=float(m in modes)
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'material':ma.name,'originalStripeMix':mix.name,'darkIsFirst':bool(darkIsFirst),'localBoundsXZ':[7.5,103.35,26.5,123.],'slope':r['selectedSlopeDzDx'],'bands':[b for b in r['bands'] if b['qualified']],'appliedModes':modes,'limits':'Measured native training band fit; extension to 21-25m x validated on separate spatial strips, fades outside. Existing palette and PBR retained. No actual appearance quality claim without matched and translated render comparison.'};(p/'public-day-ground-1146/native-anchor-1149/scene-1151-public.json').write_text(json.dumps(rep,indent=2));print('1151 local stripe fit',rep,flush=True)
