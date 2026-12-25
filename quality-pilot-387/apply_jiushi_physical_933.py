"""Physical rear Jiushi Commercial Building above existing mapped podium.
Two measured facade planes, observed roof corner and native gated dusk
atlases. Exact rear, floor spacing, reveal details and lighting inferred."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387/hsbc-south-flank-903');r=json.load(open(p/'jiushi-atlases-932-public.json'));ax=json.load(open(p/'jiushi-axes-929-public.json'))
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
O=B([r['frontCornerXZ'][0],0,r['frontCornerXZ'][1]]);T=B([r['frontAxisXZ'][0],0,r['frontAxisXZ'][1]]);S=B([r['sideAxisXZ'][0],0,r['sideAxisXZ'][1]])
L,D=r['frontLengthM'],r['sideDepthM'];base=r['bottomMassY'];top=r['mainRoofY']
def pos(u,v,y):return tuple(O+T*float(u)+S*float(v)+Vector((0,0,float(y))))
assert bpy.data.objects.get('solid building 380339829')
def material(name,col,rough,metal=0.,photo=False,night=0.):
 ma=bpy.data.materials.new('933 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 v=n.new('ShaderNodeValue');v.name='933 physical inferred night';v.outputs[0].default_value=0.;v['weight']=night;bs.inputs['Emission Color'].default_value=(.94,.78,.52,1);l.new(v.outputs[0],bs.inputs['Emission Strength'])
 if not photo:return ma
 def calc(op,a,b):
  q=n.new('ShaderNodeMath');q.operation=op
  for i,z in enumerate((a,b)):
   if isinstance(z,(int,float)):q.inputs[i].default_value=float(z)
   else:l.new(z,q.inputs[i])
  return q.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');delta=n.new('ShaderNodeVectorMath');delta.operation='SUBTRACT';l.new(geo.outputs['Position'],delta.inputs[0]);delta.inputs[1].default_value=O
 def dot(x,y):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(x,q.inputs[0]);q.inputs[1].default_value=y;return q.outputs['Value']
 Z=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],Z.inputs[0]);prev=bs.outputs[0]
 sw=n.new('ShaderNodeValue');sw.name='933 fixed native dusk';sw.outputs[0].default_value=0.
 for kind,axis,L0,normal in [('front',T,L,Vector((.995,.0988,0))),('side',S,D,Vector((.1817,-.9834,0)))]:
  uv=n.new('ShaderNodeCombineXYZ');l.new(calc('DIVIDE',dot(delta.outputs[0],axis),L0),uv.inputs[0]);l.new(calc('DIVIDE',calc('SUBTRACT',Z.outputs['Z'],42.),34.),uv.inputs[1])
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(p/f'jiushi-{kind}-932-rgba.png'),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0])
  # Only facing measured façade surfaces. Exclude rear and wrong height.
  g=calc('GREATER_THAN',dot(geo.outputs['True Normal'],normal),.72);near=calc('LESS_THAN',calc('ABSOLUTE',dot(delta.outputs[0],normal),0.),1.2)
  w=calc('MULTIPLY',calc('MULTIPLY',tx.outputs['Alpha'],g),calc('MULTIPLY',near,sw.outputs[0]));em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prev=mix.outputs[0]
 l.new(prev,out.inputs['Surface']);return ma
stone=material('warm grey stone',(.37,.35,.32),.68,photo=True)
glass=material('blue-grey glass curtainwall',(.11,.15,.16),.33,.16,True)
lit=material('warm occupied windows',(.36,.35,.25),.36,.10,True,.48)
mull=material('dark bronze mullions',(.072,.062,.057),.48,.3,False)
trim=material('pale horizontal metal spandrel',(.45,.41,.36),.62,.15,True)
roofmat=material('dark rooftop slab',(.14,.12,.105),.78)
V={};F={}
def polygon(m,verts):
 v=V.setdefault(m.name,[]);f=F.setdefault(m.name,[]);i=len(v);v.extend(verts);f.append(tuple(range(i,i+len(verts))))
def box(m,u0,u1,v0,v1,y0,y1):
 verts=[pos(u,v,y) for y in (y0,y1) for u,v in [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]]
 # T cross S is +Z; conventional outward winding.
 for ids in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:polygon(m,[verts[i] for i in ids])
def front(m,u0,u1,v,y0,y1):
 polygon(m,[pos(u0,v,y0),pos(u1,v,y0),pos(u1,v,y1),pos(u0,v,y1)])
def side(m,u,v0,v1,y0,y1):
 polygon(m,[pos(u,v1,y0),pos(u,v0,y0),pos(u,v0,y1),pos(u,v1,y1)])
# Main mass hidden lower by historic buildings. Keep podium untouched and
# remove no pre-existing geometry. Real roof has an elevated rear pavilion.
box(stone,0,L,0,D,base,top-.38)
box(roofmat,-.28,L+.28,-.22,D+.25,top-.38,top)
# Observed facade has stacked glazing bands, thick projecting beams,
# wide pale cladding columns and alternating glass bays. Positions
# regularized where photo resolution cannot determine all individual frames.
levels=np.arange(base+2.0,top-1.5,3.9)
for j,y in enumerate(levels):
 y1=min(float(y+2.45),top-.7)
 if y1<=y:continue
 for i,u in enumerate(np.arange(.55,L-.8,3.3)):
  end=min(float(u+2.7),L-.30);front(lit if (i*7+j*11)%13==0 else glass,float(u),end,-.035,float(y),y1)
  for x in [u+.06,(u+end)/2,end-.06]:front(mull,float(x-.055),float(x+.055),-.048,float(y),y1)
 for i,v in enumerate(np.arange(.55,D-.6,3.0)):
  end=min(float(v+2.45),D-.28);side(lit if (i+j*7)%9==0 else glass,-.035,float(v),end,float(y),y1)
  for x in [v+.05,(v+end)/2,end-.05]:side(mull,-.048,float(x-.045),float(x+.045),float(y),y1)
 box(trim,-.12,L+.12,-.26,.04,y-.45,y-.12)
 box(trim,-.26,.04,-.12,D+.12,y-.45,y-.12)
for u in np.arange(0,L+.1,7.8):box(stone,max(0.,u-.28),min(L,u+.28),-.18,.02,base,top-.5)
for v in np.arange(0,D+.1,8.0):box(stone,-.18,.02,max(0.,v-.22),min(D,v+.22),base,top-.5)
# The elevated rear roof is anchored at the triangulated corner, upper
# plan inferred from the measured roof-axis directions and footprint bounds.
R=B(r['roofCornerWorldM']);A=B(ax['leftAxisWorld']);Q=B(ax['rightAxisWorld'])
def cap(u,v,y):return tuple(R+A*float(u)+Q*float(v)+Vector((0,0,float(y-R.z))))
def capbox(m,u0,u1,v0,v1,y0,y1):
 v=[cap(u,w,y) for y in [y0,y1] for u,w in [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]]
 for ids in [(0,1,2,3),(7,6,5,4),(4,5,1,0),(5,6,2,1),(6,7,3,2),(7,4,0,3)]:polygon(m,[v[i] for i in ids])
capbox(stone,0,13.,0,45.,base,R.z-.7)
capbox(roofmat,-.35,13.35,-.35,45.35,R.z-.7,R.z)
for y in [R.z-5.2,R.z-2.6]:capbox(trim,-.08,13.08,-.13,45.13,y-.30,y+.03)
for name,verts in V.items():
 me=bpy.data.meshes.new(name+' building mesh');me.from_pydata(verts,[],F[name]);me.update();me.materials.append(bpy.data.materials[name]);o=bpy.data.objects.new(name+' Jiushi commercial rear building',me);bpy.context.collection.objects.link(o);o.pass_index=6033;o['933 candidate']=True
 print('933',name,len(F[name]),flush=True)
