"""Source-native observed daylight on physical south-facing city landmarks.
Three TRAIN calibrated radial cameras, actual cropped source masks,
world-space fixed projection, two-source photometric corroboration and
true-normal facing. No camera-following billboard or sky projection.
A previously measured finance-tower candidate is enabled only in DAY
alternative if absent from the active scene and no geometry conflict.
"""
import bpy,os,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363';Q=json.load(open(d/'sources-1363-private.json'))
# Preserve exact existing authored tower geometry if present. Otherwise
# reuse the earlier source/OSM-constrained candidate with its duplicate check.
prior_names={o.name for o in bpy.data.objects};finance_exists=any(o.name.startswith('985 ') for o in bpy.data.objects);created=[]
if not finance_exists and os.getenv('BUND_SKIP_FINANCE_GEOMETRY','0')!='1':
 try:
  exec(compile((p/'apply_south_finance_985.py').read_text(),'985 candidate','exec'),{'__name__':'__main__'})
 except AssertionError as ex:
  # The legacy 985 script's only upfront failures are geometry conflict or
  # strict map association; do not force duplicate insertion.
  assert {o.name for o in bpy.data.objects}==prior_names,'Partial 985 creation; stop'
  print('1364 finance candidate not inserted',str(ex)[:300],flush=True)
 created=[o for o in bpy.data.objects if o.name not in prior_names and o.name.startswith('985 ')]
base=bpy.app.driver_namespace['apply_selected_923'];toggles=[];affected=[]
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
for ma in list(bpy.data.materials):
 tower='bund' if ma.name.startswith('873 ') and not any(w in ma.name for w in ('crown','dark upper roof')) else 'finance' if ma.name.startswith('985 ') else None
 if not tower or not ma.use_nodes:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next((q for q in n if q.type=='OUTPUT_MATERIAL'),None)
 if not out or not out.inputs['Surface'].is_linked:continue
 original=out.inputs['Surface'].links[0].from_socket
 def op(name,a,b):
  q=n.new('ShaderNodeMath');q.operation=name
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):q.inputs[i].default_value=v
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def vec(name,a,b=None):
  q=n.new('ShaderNodeVectorMath');q.operation=name;l.new(a,q.inputs[0])
  if b is not None:
   if isinstance(b,Vector):q.inputs[1].default_value=b
   else:l.new(b,q.inputs[1])
  return q.outputs['Value'] if name in ('DOT_PRODUCT','DISTANCE') else q.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');sw=n.new('ShaderNodeValue');sw.name='1373 native south '+tower+' day switch';sw.outputs[0].default_value=0.;toggles.append((sw,tower));sources={}
 for q in [r for r in Q if r['tower']==tower]:
  R=np.asarray(q['rotationWorldToCamera']);delta=vec('SUBTRACT',geo.outputs['Position'],B(q['cameraWorldM']));X=vec('DOT_PRODUCT',delta,B(R[0]));Y=vec('DOT_PRODUCT',delta,B(R[1]));Z=vec('DOT_PRODUCT',delta,B(R[2]));den=op('MAXIMUM',Z,.01);x=op('DIVIDE',X,den);y=op('DIVIDE',Y,den);r2=op('ADD',op('MULTIPLY',x,x),op('MULTIPLY',y,y));k1,k2=q['radial'];f=op('ADD',1.,op('ADD',op('MULTIPLY',r2,k1),op('MULTIPLY',op('MULTIPLY',r2,r2),k2)))
  fx,fy,cx,cy=q['intrinsicsNormalized'];u=op('ADD',cx,op('MULTIPLY',op('MULTIPLY',x,f),fx));v=op('ADD',cy,op('MULTIPLY',op('MULTIPLY',y,f),fy));W,H=q['fullSize'];a,b,c,e=q['cropNativePx'];uv=n.new('ShaderNodeCombineXYZ');l.new(op('MULTIPLY',op('SUBTRACT',u,a/W),W/(c-a)),uv.inputs[0]);l.new(op('SUBTRACT',1.,op('MULTIPLY',op('SUBTRACT',v,b/H),H/(e-b))),uv.inputs[1])
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/q['file']),check_existing=True);t.extension='CLIP';t.interpolation='Linear';l.new(uv.outputs[0],t.inputs[0])
  facing=vec('DOT_PRODUCT',geo.outputs['True Normal'],vec('NORMALIZE',delta));front=op('GREATER_THAN',op('MULTIPLY',facing,-1.),.16);gate=op('MULTIPLY',op('MULTIPLY',front,op('GREATER_THAN',Z,1.)),t.outputs['Alpha']);sources[q['sourceIndex']]=(t.outputs['Color'],gate)
 # Real source alpha and same 3-D surface projected into another known
 # training camera; compare in scene-linear color. Primary image fixed.
 cur=original
 for k in (3,0,1):
  if k not in sources:continue
  col,a=sources[k];ok=[]
  for j,(other,b) in sources.items():
   if j==k:continue
   e=vec('DISTANCE',col,other);ok.append(op('MULTIPLY',op('GREATER_THAN',b,.25),op('LESS_THAN',e,.10)))
  w=op('MULTIPLY',a,op('MAXIMUM',ok[0],ok[1]));w=op('MULTIPLY',op('MULTIPLY',w,sw.outputs[0]),.92)
  em=n.new('ShaderNodeEmission');l.new(col,em.inputs['Color']);em.inputs['Strength'].default_value=1.;mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(cur,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);cur=mix.outputs[0]
 l.new(cur,out.inputs['Surface']);affected.append({'material':ma.name,'tower':tower})
assert any(q['tower']=='bund' for q in affected),affected
def mode(m):
 base(m);common=os.environ.get('BUND_SOUTH_DAY_NATIVE','0')=='1';bd=m=='day' and (common or os.environ.get('BUND_SOUTH_DAY_BUND','0')=='1');fn=m=='day' and (common or os.environ.get('BUND_SOUTH_DAY_FINANCE','0')=='1')
 for sw,tower in toggles:sw.outputs[0].default_value=float(bd if tower=='bund' else fn)
 for ob in created:ob.hide_render=not fn
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-split-1373-public.json').write_text(json.dumps({'affectedMaterials':affected,'newFinanceObjects':len(created),'existingFinanceGeometry':finance_exists,'limits':'Native source colors on actual fixed modeled building surfaces, radial projection, normal facing and two-image photometric corroboration. Source crop alpha and physical geometry are approximate; no full skyline/near-field realism claim. Day-only switch, actual reserve and walking comparisons required.'},indent=2));print('1364 south day materials',len(affected),'finance geometry created',len(created),flush=True)
