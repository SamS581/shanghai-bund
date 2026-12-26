"""Optional actual 2025 CC0 radiance on existing measured Customs front and
north side. Fixed physical UV/world positions, no billboard; night only.
Current source is training, test on other wholly excluded photographs."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'customs-cc0-night-1165/atlas-1167';r=json.load(open(d/'report-1167-public.json'))['faces'];m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'))
C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0));gates=[];rows=[]
for ma in bpy.data.materials:
 if not ma.use_nodes:continue
 face='east' if ma.name.startswith(('landmark 679 east observed remapped','679 east stone','679 east glazing')) else 'north' if ma.name.startswith(('679 north stone','679 north glazing')) else None
 if not face:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry')
 def val(op,a,b):
  j=n.new('ShaderNodeMath');j.operation=op
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):j.inputs[i].default_value=v
   else:l.new(v,j.inputs[i])
  return j.outputs[0]
 def dot(a,b):
  j=n.new('ShaderNodeVectorMath');j.operation='DOT_PRODUCT';l.new(a,j.inputs[0]);j.inputs[1].default_value=b;return j.outputs['Value']
 sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;u=dot(sub.outputs[0],nb if face=='east' else eb);sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);lo,hi=r[face]['alongRangeM'];y0,y1=r[face]['heightRangeM'];uv=n.new('ShaderNodeCombineXYZ');l.new(val('DIVIDE',val('SUBTRACT',u,lo),hi-lo),uv.inputs[0]);l.new(val('DIVIDE',val('SUBTRACT',sep.outputs['Z'],y0),y1-y0),uv.inputs[1])
 tx=n.new('ShaderNodeTexImage');tx.name='1168 actual 2025 Customs source';tx.image=bpy.data.images.load(str(d/f'{face}-2025-night-1167-rgba.png'),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);sw=n.new('ShaderNodeValue');sw.name='1168 new 2025 atlas activation';sw.outputs[0].default_value=0;gates.append(sw)
 faceNormal=eb if face=='east' else nb;gate=val('GREATER_THAN',val('ABSOLUTE',dot(geo.outputs['True Normal'],faceNormal),0),.65)
 weight=val('MULTIPLY',val('MULTIPLY',gate,tx.outputs['Alpha']),sw.outputs[0]);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(weight,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);rows.append({'material':ma.name,'face':face})
assert len(rows)>=4,rows
previous=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 previous(mode)
 for gate in gates:gate.outputs[0].default_value=.78 if mode=='night' else 0
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1168-public.json').write_text(json.dumps({'materials':rows,'mode':'night only','blend':.78,'limits':'Physical existing face coordinates, real modern photo. Appearance test must use separate photo or translated viewpoint.'},indent=2));print('1168 2025 Customs night atlas',rows,flush=True)
