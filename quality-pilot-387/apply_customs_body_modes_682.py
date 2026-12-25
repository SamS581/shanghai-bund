"""Separate actual daytime and night facade radiance on the new physical
Customs body. Existing dusk render is unaffected when the mode is disabled.
Partial north daylight and old front fallback not claimed as measured."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';s=p/'customs-side-672';m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));b=json.load(open(s/'body-day-681-report-private.json'));nr=json.load(open(s/'east-body-night-680-report-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0))
def add(ma,file,A,ar,hr,mode,weight):
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(x for x in n if x.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=A;sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);uv=n.new('ShaderNodeCombineXYZ')
 def val(op,a,b):
  j=n.new('ShaderNodeMath');j.operation=op
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):j.inputs[i].default_value=v
   else:l.new(v,j.inputs[i])
  return j.outputs[0]
 l.new(val('DIVIDE',val('SUBTRACT',dot.outputs['Value'],ar[0]),ar[1]-ar[0]),uv.inputs[0]);l.new(val('DIVIDE',val('SUBTRACT',sep.outputs['Z'],hr[0]),hr[1]-hr[0]),uv.inputs[1]);t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(file),check_existing=True)
 if not t.image.packed_file:t.image.pack()
 t.extension='CLIP';t.interpolation='Linear';l.new(uv.outputs[0],t.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs[0]);switch=n.new('ShaderNodeValue');switch.name='682 observed '+mode;switch.outputs[0].default_value=0.;switch['modeWeight']=weight;q0=n.new('ShaderNodeMixShader');l.new(val('MULTIPLY',t.outputs['Alpha'],switch.outputs[0]),q0.inputs[0]);l.new(base,q0.inputs[1]);l.new(em.outputs[0],q0.inputs[2]);l.new(q0.outputs[0],out.inputs['Surface'])
rows=[]
for ma in list(bpy.data.materials):
 if not ma.use_nodes:continue
 if ma.name.startswith(('landmark 679 east observed remapped','679 east stone','679 east glazing')):
  add(ma,s/'east-body-day-681-rgba.png',nb,b['east']['alongRangeM'],b['east']['heightRangeM'],'day',.89);add(ma,s/'east-body-night-680-rgba.png',nb,nr['alongRangeM'],nr['heightRangeM'],'night',.90);rows.append(ma.name)
 elif ma.name.startswith(('679 north stone','679 north glazing')):
  add(ma,s/'north-body-day-681-rgba.png',eb,b['north']['alongRangeM'],b['north']['heightRangeM'],'day',.78);rows.append(ma.name)
print('682',rows,flush=True)
