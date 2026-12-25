"""Source-native DUSK imagery on fixed physical tower surfaces; mask
projection by actual source silhouette and normal-facing camera. Primary
camera fixed (not viewer dependent); two fallback cameras fill only gaps.
Preserve modeled crown, no planar sky picture. Actual test required."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387/bund-center-871');rows={q['key']:q for q in json.load(open(p/'body-884-private.json'))}
affected=[]
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
for ma in list(bpy.data.materials):
 if not ma.name.startswith('873 ') or any(w in ma.name for w in ['crown','dark upper roof']):continue
 if not ma.use_nodes:continue
 nt=ma.node_tree;n=nt.nodes;l=nt.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prior=out.inputs['Surface'].links[0].from_socket
 def op(name,a,b):
  q=n.new('ShaderNodeMath');q.operation=name
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):q.inputs[i].default_value=v
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def vecop(name,a,b=None):
  q=n.new('ShaderNodeVectorMath');q.operation=name;l.new(a,q.inputs[0])
  if b is not None:
   if isinstance(b,Vector):q.inputs[1].default_value=b
   else:l.new(b,q.inputs[1])
  return q.outputs['Value'] if name=='DOT_PRODUCT' else q.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');toggle=n.new('ShaderNodeValue');toggle.name='885 physical native dusk body';toggle.outputs[0].default_value=0.
 # Lowest priority first. Primary 199 remains fixed for well-supported surfaces.
 for k in [175,245,199]:
  q=rows[k];C=B(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);delta=vecop('SUBTRACT',geo.outputs['Position'],C)
  X=vecop('DOT_PRODUCT',delta,B(R[0]));Y=vecop('DOT_PRODUCT',delta,B(R[1]));Z=vecop('DOT_PRODUCT',delta,B(R[2]));den=op('MAXIMUM',Z,.01)
  uv=n.new('ShaderNodeCombineXYZ');f=q['focalPx']/768.;l.new(op('ADD',.5,op('MULTIPLY',op('DIVIDE',X,den),f)),uv.inputs[0]);l.new(op('SUBTRACT',.5,op('MULTIPLY',op('DIVIDE',Y,den),f)),uv.inputs[1])
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(p/q['file']),check_existing=True);tx.extension='CLIP';tx.interpolation='Linear';l.new(uv.outputs[0],tx.inputs[0])
  # Use true normal and facing: source rays cannot color hidden rear faces.
  facing=vecop('DOT_PRODUCT',geo.outputs['True Normal'],vecop('NORMALIZE',delta));gate=op('GREATER_THAN',op('MULTIPLY',facing,-1.),.20)
  w=op('MULTIPLY',op('MULTIPLY',tx.outputs['Alpha'],gate),op('MULTIPLY',toggle.outputs[0],.88))
  em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.0;l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
 l.new(prior,out.inputs['Surface']);affected.append(ma.name)
rep={'affectedMaterials':affected,'sourceTrainingViews':[175,245,199],'primarySource':199,'limits':'Fixed world-space source projection onto physical geometry with silhouette and normal facing gates. No guaranteed exact alignment of all mullions. Native dusk only; actual holdout before selection.'};(p/'scene-885-public.json').write_text(json.dumps(rep,indent=2));print('885',rep,flush=True)
