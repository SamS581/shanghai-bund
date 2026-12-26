"""Native daylight texture on the ACTUAL visible southern finance spire
identified by physical raycast 1373, not a duplicate geometry insertion.
Copy only the existing object's material slots, preserve original mesh
geometry. Project three calibrated train source crops, normal facing and
two-image corroboration. Mode guard restores exact original slots outside
the candidate. Actual independent reserve and translated views required."""
import bpy,json,os,numpy as np
from pathlib import Path
from mathutils import Vector
d=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363';Q=[q for q in json.load(open(d/'sources-1363-private.json')) if q['tower']=='finance'];assert len(Q)==3
r=json.load(open(d/'occlusion-1373-public.json'));a=next(q for q in r['rows'] if q['tower']=='finance' and q['variant']=='base');b=next(q for q in r['rows'] if q['tower']=='finance' and q['variant']=='native');key='solid south spire measured crown 474';assert a['frontmostCounts'][key]>=80 and b['frontmostCounts'][key]==a['frontmostCounts'][key]
ob=bpy.data.objects[key];assert ob.type=='MESH' and len(ob.data.polygons)==r['frontmostObjectBounds'][key]['faceCount'];assert len(ob.material_slots)>0
# Use object-level slot overrides, not modifications of any shared data mesh.
origSlots=[(s.link,s.material) for s in ob.material_slots];copies=[];toggles=[];created={}
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
for slot in ob.material_slots:
 old=slot.material;assert old is not None and old.use_nodes,old
 if old.name in created:copies.append(created[old.name]);continue
 ma=old.copy();ma.name='1397 active spire native '+old.name;n=ma.node_tree.nodes;l=ma.node_tree.links;out=next((q for q in n if q.type=='OUTPUT_MATERIAL' and q.is_active_output),None);assert out and out.inputs['Surface'].is_linked
 original=out.inputs['Surface'].links[0].from_socket
 def op(name,a,b):
  q=n.new('ShaderNodeMath');q.operation=name
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):q.inputs[i].default_value=float(v)
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def vec(name,a,b=None):
  q=n.new('ShaderNodeVectorMath');q.operation=name;l.new(a,q.inputs[0])
  if b is not None:
   if isinstance(b,Vector):q.inputs[1].default_value=b
   else:l.new(b,q.inputs[1])
  return q.outputs['Value'] if name in ('DOT_PRODUCT','DISTANCE') else q.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');sw=n.new('ShaderNodeValue');sw.name='1397 existing active spire day native';sw.outputs[0].default_value=1.;toggles.append(sw);sources={}
 for q in Q:
  R=np.asarray(q['rotationWorldToCamera']);delta=vec('SUBTRACT',geo.outputs['Position'],B(q['cameraWorldM']));X=vec('DOT_PRODUCT',delta,B(R[0]));Y=vec('DOT_PRODUCT',delta,B(R[1]));Z=vec('DOT_PRODUCT',delta,B(R[2]));den=op('MAXIMUM',Z,.01);x=op('DIVIDE',X,den);y=op('DIVIDE',Y,den);r2=op('ADD',op('MULTIPLY',x,x),op('MULTIPLY',y,y));k1,k2=q['radial'];f=op('ADD',1.,op('ADD',op('MULTIPLY',r2,k1),op('MULTIPLY',op('MULTIPLY',r2,r2),k2)));fx,fy,cx,cy=q['intrinsicsNormalized'];u=op('ADD',cx,op('MULTIPLY',op('MULTIPLY',x,f),fx));v=op('ADD',cy,op('MULTIPLY',op('MULTIPLY',y,f),fy));W,H=q['fullSize'];a0,b0,c,e=q['cropNativePx'];uv=n.new('ShaderNodeCombineXYZ');l.new(op('MULTIPLY',op('SUBTRACT',u,a0/W),W/(c-a0)),uv.inputs[0]);l.new(op('SUBTRACT',1.,op('MULTIPLY',op('SUBTRACT',v,b0/H),H/(e-b0))),uv.inputs[1])
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/q['file']),check_existing=True);t.extension='CLIP';t.interpolation='Linear';l.new(uv.outputs[0],t.inputs[0]);facing=vec('DOT_PRODUCT',geo.outputs['True Normal'],vec('NORMALIZE',delta));front=op('GREATER_THAN',op('MULTIPLY',facing,-1.),.16);gate=op('MULTIPLY',op('MULTIPLY',front,op('GREATER_THAN',Z,1.)),t.outputs['Alpha']);sources[q['sourceIndex']]=(t.outputs['Color'],gate)
 # Two-source scene-linear corroboration, no reserve image access.
 cur=original
 for k in (3,0,1):
  col,a0=sources[k];agree=[]
  for j,(other,b0) in sources.items():
   if j==k:continue
   e=vec('DISTANCE',col,other);agree.append(op('MULTIPLY',op('GREATER_THAN',b0,.25),op('LESS_THAN',e,.10)))
  w=op('MULTIPLY',op('MULTIPLY',a0,op('MAXIMUM',agree[0],agree[1])),.92);em=n.new('ShaderNodeEmission');l.new(col,em.inputs['Color']);em.inputs['Strength'].default_value=1.;mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(cur,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);cur=mix.outputs[0]
 l.new(cur,out.inputs['Surface']);created[old.name]=ma;copies.append(ma)
assert len(copies)==len(origSlots),len(copies)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);active=m=='day' and os.getenv('BUND_FINANCE_EXISTING_DAY_NATIVE','0')=='1'
 for i,s in enumerate(ob.material_slots):
  oldLink,oldMat=origSlots[i]
  if active:s.link='OBJECT';s.material=copies[i]
  else:
   s.link='OBJECT';s.material=oldMat;s.link=oldLink
 # Existing geometry and mode visibility managed solely by prior hooks.
bpy.app.driver_namespace['apply_selected_923']=mode
rows=[]
for m in ('day','dusk','night'):
 os.environ['BUND_FINANCE_EXISTING_DAY_NATIVE']='0';mode(m);a=[(s.link,s.material.name) for s in ob.material_slots];vis=ob.hide_render;os.environ['BUND_FINANCE_EXISTING_DAY_NATIVE']='1';mode(m);b=[(s.link,s.material.name) for s in ob.material_slots];changed=sum(x!=y for x,y in zip(a,b));assert (changed>0)==(m=='day') and ob.hide_render==vis,m;rows.append({'mode':m,'materialSlotsChanged':changed,'visibilityChanged':False})
os.environ['BUND_FINANCE_EXISTING_DAY_NATIVE']='0';mode('day')
(d/'scene-1397-public.json').write_text(json.dumps({'exactActiveObject':key,'existingFaces':len(ob.data.polygons),'copiedMaterials':len(created),'modeChecks':rows,'geometryChanged':False,'limits':'Source-native projected color on existing world geometry, 3 calibrated train source crops and two-source corroboration. Only object-level slot assignment changes; no duplicate or new geometry. Actual reserve and walking comparisons required.'},indent=2));print('1397 existing visible finance spire mode check',rows,flush=True)
