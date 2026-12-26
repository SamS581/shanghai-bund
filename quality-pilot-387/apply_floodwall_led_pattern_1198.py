"""Night-only waterfall-style LED material on actual authored floodwall.
World-space position and rail proximity mask, existing stone and geometry
unchanged. Emission participates in Cycles reflections, no pasted river
reflection. Documented LED effect, not actual flowing water."""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'floodwall-night-1196';cfg=json.load(open(d/'pattern-1198-public.json'));r=json.load(open(d/'floodwall-light-1197-public.json'));im=bpy.data.images.load(str(d/'floodwall-led-1198-rgb.png'),check_existing=True);im.colorspace_settings.name='Non-Color'
color=tuple(cfg['colorBlueNormalizedLinear']);state=os.getenv('BUND_LED_EFFECT_STATE','blue')
if state=='magenta':
 rgb=np.array(r['source00']['brightMagentaMedianSRGB']);lin=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);color=tuple(lin/max(lin))
power=float(np.clip(float(os.getenv('BUND_LED_EFFECT_STRENGTH','1.35')),.05,4));gates=[];updated=[]
def mathnode(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(int,float)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith(('continuous physical seawall','actual west retaining shoreline under deck')):continue
 o.data=o.data.copy()
 for j,ma0 in enumerate(list(o.data.materials)):
  if not ma0 or not ma0.use_nodes:continue
  ma=ma0.copy();ma.name='1198 floodwall LED '+o.name+' '+ma0.name;n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL')
  if not out.inputs['Surface'].is_linked:continue
  prev=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);N=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Normal'],N.inputs[0]);z=mathnode(n,l,'MULTIPLY',sep.outputs[1],-1);u=mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',z,cfg['stationMinM']),cfg['stationMaxM']-cfg['stationMinM']);v=mathnode(n,l,'DIVIDE',mathnode(n,l,'ADD',sep.outputs[2],5.55),3.75)
  uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1]);tex=n.new('ShaderNodeTexImage');tex.image=im;tex.extension='CLIP';l.new(uv.outputs[0],tex.inputs[0]);rgb=n.new('ShaderNodeSeparateColor');l.new(tex.outputs[0],rgb.inputs[0])
  expected=mathnode(n,l,'SUBTRACT',mathnode(n,l,'MULTIPLY',rgb.outputs[1],200.),50.);xd=mathnode(n,l,'ABSOLUTE',mathnode(n,l,'SUBTRACT',sep.outputs[0],expected));xgate=mathnode(n,l,'MINIMUM',1.,mathnode(n,l,'MAXIMUM',0.,mathnode(n,l,'MULTIPLY',mathnode(n,l,'SUBTRACT',2.8,xd),1.0)))
  normalgate=mathnode(n,l,'LESS_THAN',mathnode(n,l,'ABSOLUTE',N.outputs[2]),.72);g=mathnode(n,l,'MULTIPLY',rgb.outputs[0],normalgate);g=mathnode(n,l,'MULTIPLY',g,xgate)
  active=n.new('ShaderNodeValue');active.name='1198 night floodwall activation';active.outputs[0].default_value=0.;gates.append(active);g=mathnode(n,l,'MULTIPLY',g,active.outputs[0]);g=mathnode(n,l,'MULTIPLY',g,power)
  em=n.new('ShaderNodeEmission');em.inputs['Color'].default_value=(*color,1);l.new(g,em.inputs['Strength']);ad=n.new('ShaderNodeAddShader');l.new(prev,ad.inputs[0]);l.new(em.outputs[0],ad.inputs[1]);l.new(ad.outputs[0],out.inputs['Surface']);o.data.materials[j]=ma;updated.append({'object':o.name,'originalMaterial':ma0.name,'faces':len(o.data.polygons)})
assert updated,'No actual authored floodwall surface found'
prevMode=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prevMode(m)
 for q in gates:q.outputs[0].default_value=float(m=='night')
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-led-1198-public.json').write_text(json.dumps({'candidateSurfaceAssignments':updated,'mode':'night only','representativeColorState':state,'estimatedEmissionStrength':power,'limits':'Existing modeled wall surface only; LED effect supports actual reflections in physical renderer. Inferred installation spacing and color state, no motion or exact luminaire measurements.'},indent=2));print('1198 floodwall surface assignments',len(updated),flush=True)
