"""Mode-specific partial night source atlas on existing physical Customs
House body. New detail on fixed surfaces rather than a facade billboard.
Do not enable in day or dusk; alternate modes are byte unchanged."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'customs-night-flank-909';r=json.load(open(d/'atlas-911-public.json'));m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'))
C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0))
def apply(ma,face):
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry')
 def val(op,a,b):
  j=n.new('ShaderNodeMath');j.operation=op
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):j.inputs[i].default_value=v
   else:l.new(v,j.inputs[i])
  return j.outputs[0]
 def dot(a,b):
  j=n.new('ShaderNodeVectorMath');j.operation='DOT_PRODUCT';l.new(a,j.inputs[0]);j.inputs[1].default_value=b;return j.outputs['Value']
 sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;u=dot(sub.outputs[0],nb if face=='east' else eb)
 sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);lo,hi=r[face]['alongRangeM'];y0,y1=r[face]['heightRangeM'];uv=n.new('ShaderNodeCombineXYZ');l.new(val('DIVIDE',val('SUBTRACT',u,lo),hi-lo),uv.inputs[0]);l.new(val('DIVIDE',val('SUBTRACT',sep.outputs['Z'],y0),y1-y0),uv.inputs[1])
 tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(d/('east-detail-night-911-rgba.png' if face=='east' else face+'-side-night-911-rgba.png')),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);sw=n.new('ShaderNodeValue');sw.name='912 physical night archive detail';sw['weight']=.78 if face=='east' else .85;sw.outputs[0].default_value=0.
 faceNormal=eb if face=='east' else nb if face=='north' else -nb
 gate=val('GREATER_THAN',val('ABSOLUTE',dot(geo.outputs['True Normal'],faceNormal),0),.65)
 w=val('MULTIPLY',val('MULTIPLY',gate,tx.outputs['Alpha']),sw.outputs[0]);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
rows=[]
for ma in bpy.data.materials:
 if not ma.use_nodes:continue
 face='east' if ma.name.startswith(('landmark 679 east observed remapped','679 east stone','679 east glazing')) else 'north' if ma.name.startswith(('679 north stone','679 north glazing')) else 'south' if ma.name.startswith(('679 south stone','679 south glazing')) else None
 if face:apply(ma,face);rows.append({'material':ma.name,'face':face})
assert len(rows)>=6,rows
(d/'scene-912-public.json').write_text(json.dumps({'materials':rows,'limits':'2025 front light color with historic detail; side radiance from 2013/14 source with conservative warm transfer, unobserved remainder physical wash. Actual new viewpoints required.'},indent=2));print('912',rows,flush=True)
