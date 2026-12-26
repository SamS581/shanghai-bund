"""Day-only native original-resolution granite detail. Replace the old
selected dusk-derived relative grain (never stack a second grain multiplier)
with separate physically scaled light / dark stripe source material maps.
Optional bounded stripe contrast correction uses TRAIN relative palette only;
existing joints, geometry, roughness, normal and dusk/night remain unchanged."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336/material-1338';A=json.load(open(p/'material-1338-public.json'))['materials'];ims={}
for k,q in A.items():
 im=bpy.data.images.load(str(p/q['file']),check_existing=True);im.colorspace_settings.name='Non-Color';ims[k]=im
def lin(x):
 a=np.asarray(x);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
sourceRatio=float(np.mean(lin(A['dark']['medianSourceRGB']))/np.mean(lin(A['light']['medianSourceRGB'])))
gates=[];paletteRows=[];rows=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('physically tiled paving tile-'):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;old=n.get('Native grain diffuse multiplier 496')
 if not old or old.type!='MIX_RGB' or not old.inputs[2].is_linked:
  print('1339 missing selected grain multiplier; skip',ma.name,flush=True);continue
 orig=old.inputs[2].links[0].from_socket;fac0=float(old.inputs[0].default_value)
 candidates=[]
 for q in n:
  if q.type!='MIX_RGB' or not q.inputs[0].is_linked or q.inputs[1].is_linked or q.inputs[2].is_linked:continue
  a=np.array(q.inputs[1].default_value[:3]);b=np.array(q.inputs[2].default_value[:3]);src=q.inputs[0].links[0].from_node
  if abs(a.mean()-b.mean())>.045 and src.type=='MATH' and src.operation in ('GREATER_THAN','LESS_THAN','COMPARE','ADD'):candidates.append(q)
 # Do not modify unrelated color blends; if unambiguous stripe is absent,
 # use light material grain only and preserve all stripe palette constants.
 stripe=candidates[0] if len(candidates)==1 else None;darkMask=None
 if stripe:
  a=np.array(stripe.inputs[1].default_value[:3]);b=np.array(stripe.inputs[2].default_value[:3]);darkIndex=1 if a.mean()<b.mean() else 2;darkMask=stripe.inputs[0].links[0].from_socket
  if darkIndex==1:
   w=n.new('ShaderNodeMath');w.operation='SUBTRACT';w.inputs[0].default_value=1.;l.new(darkMask,w.inputs[1]);darkMask=w.outputs[0]
  dark=np.array(stripe.inputs[darkIndex].default_value[:3]);light=np.array(stripe.inputs[3-darkIndex].default_value[:3]);priorRatio=float(np.mean(dark)/max(np.mean(light),1e-5));factor=float(np.clip((.35*priorRatio+.65*sourceRatio)/max(priorRatio,1e-6),.60,1.10));paletteRows.append((stripe.inputs[darkIndex],tuple(dark)+(1.,),tuple(np.clip(dark*factor,0,1))+(1.,),priorRatio,factor))
 pos=n.new('ShaderNodeNewGeometry');f={}
 for k,t in A.items():
  x,y=t['tileExtentM'];g=n.new('ShaderNodeVectorMath');g.operation='MULTIPLY';g.inputs[1].default_value=(1/x,1/y,0);l.new(pos.outputs['Position'],g.inputs[0]);tx=n.new('ShaderNodeTexImage');tx.name='1339 original public day '+k+' granite';tx.image=ims[k];tx.extension='REPEAT';tx.interpolation='Linear';l.new(g.outputs[0],tx.inputs[0]);scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=2.;l.new(tx.outputs['Color'],scale.inputs[0]);f[k]=scale.outputs[0]
 new=f['light']
 if darkMask is not None:
  mx=n.new('ShaderNodeMixRGB');l.new(darkMask,mx.inputs[0]);l.new(f['light'],mx.inputs[1]);l.new(f['dark'],mx.inputs[2]);new=mx.outputs[0]
 gate=n.new('ShaderNodeValue');gate.name='1339 original day granite mode';gate.outputs[0].default_value=0.;m=n.new('ShaderNodeMixRGB');l.new(gate.outputs[0],m.inputs[0]);l.new(orig,m.inputs[1]);l.new(new,m.inputs[2]);l.new(m.outputs[0],old.inputs[2]);gates.append((gate,old,fac0));rows.append({'material':ma.name,'stripeMaskQualified':stripe is not None})
assert len(gates)>=10,len(gates)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);v=os.getenv('BUND_DAY_GRANITE','off');use=m=='day' and v in ('grain','contrast')
 for g,old,orig in gates:g.outputs[0].default_value=float(use);old.inputs[0].default_value=.88 if use else orig
 for s,orig,c,ratio,factor in paletteRows:s.default_value=c if m=='day' and v=='contrast' else orig
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1339-public.json').write_text(json.dumps({'materials':rows,'separateStripeMaskCount':sum(q['stripeMaskQualified'] for q in rows),'sourceDarkLightLinearRatio':sourceRatio,'paletteCandidates':[{'priorRatio':q[3],'boundedDarkFactor':q[4]} for q in paletteRows],'limits':'Original-fidelity source material style, no stack of old and new grain. Grain-only and bounded contrast variants. Day-only. Existing PBR normals, geometry and other modes preserved; actual reserve comparison required.'},indent=2));print('1339 original day granite',len(gates),'stripe materials',len(paletteRows),'source ratio',sourceRatio,flush=True)
