"""Fixed near-face source atlas on existing 887 geometry. Explicit glazing
and narrow dark window shapes inferred from repeated actual visual features.
No new measured plane: the photometric fit failed its reserved-view test."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path('quality-pilot-387/bund-center-neighbor-952');r=json.load(open(p/'neighbor-atlases-956-public.json'))
def V(xz):return Vector((float(xz[0]),float(-xz[1]),0.))
O=V(r['cornerXZ']);T=V(r['frontAxisXZ']);S=V(r['sideAxisXZ'])
def calc(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,z in enumerate((a,b)):
  if isinstance(z,(int,float)):q.inputs[i].default_value=float(z)
  else:l.new(z,q.inputs[i])
 return q.outputs[0]
def dot(n,l,a,b):
 q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(a,q.inputs[0]);q.inputs[1].default_value=b;return q.outputs['Value']
for ma in list(bpy.data.materials):
 if not ma.use_nodes or ma.name not in ('887 warm grey limestone','887 muted green glazing','887 pale reflected glass','887 roof dark grey panels'):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=n.get('Material Output');base=out.inputs['Surface'].links[0].from_socket;g=n.new('ShaderNodeNewGeometry');delta=n.new('ShaderNodeVectorMath');delta.operation='SUBTRACT';l.new(g.outputs['Position'],delta.inputs[0]);delta.inputs[1].default_value=O
 Z=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],Z.inputs[0]);sw=n.new('ShaderNodeValue');sw.name='957 fixed native dusk';sw.outputs[0].default_value=.75
 for kind,ax,L,norm in [('front',T,18.,-S),('side',S,16.,-T)]:
  uv=n.new('ShaderNodeCombineXYZ');l.new(calc(n,l,'DIVIDE',dot(n,l,delta.outputs[0],ax),L),uv.inputs[0]);l.new(calc(n,l,'DIVIDE',calc(n,l,'SUBTRACT',Z.outputs['Z'],51.55),24.),uv.inputs[1])
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(p/f'neighbor-{kind}-956-primary.png'),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);normal=calc(n,l,'GREATER_THAN',dot(n,l,g.outputs['True Normal'],norm),.75);dist=calc(n,l,'LESS_THAN',calc(n,l,'ABSOLUTE',dot(n,l,delta.outputs[0],norm),0.),.65)
  w=calc(n,l,'MULTIPLY',calc(n,l,'MULTIPLY',tx.outputs['Alpha'],normal),calc(n,l,'MULTIPLY',dist,sw.outputs[0]));em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);base=mix.outputs[0]
 l.new(base,out.inputs['Surface'])
def material(name,rgb,rough,metal=0):
 ma=bpy.data.materials.new('957 '+name);ma.use_nodes=True;bs=ma.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*rgb,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;return ma
glass=material('vertical green glazing',(.23,.38,.35),.31,.25);dark=material('shaded narrow window opening',(.047,.071,.064),.42,.13);trim=material('bronze sash',(.12,.16,.14),.42,.3);stone=material('projecting limestone piers',(.38,.35,.33),.73)
data={}
def box(ma,e0,e1,t0,t1,y0,y1):
 v,f=data.setdefault(ma.name,([],[]));i=len(v)
 for y in [y0,y1]:
  for e,t in [(e0,t0),(e1,t0),(e1,t1),(e0,t1)]:v.append(O+S*float(e)+T*float(t)+Vector((0.,0.,float(y))))
 f.extend(tuple(i+j for j in face) for face in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
# The repeated source shows a broad vertical teal stripe and two narrow
# dark window rows. Their exact dimensions below the observed belt remain inferred.
box(glass,-.09,-.025,6.2,10.8,51.85,59.62)
for y in np.arange(52.8,59.5,1.65):box(trim,-.13,-.085,6.15,10.85,y-.055,y+.055)
for t in (6.2,8.5,10.8):box(trim,-.14,-.085,t-.065,t+.065,51.85,59.62)
for t in (2.7,14.2):
 for y in np.arange(53.,59.4,1.8):box(dark,-.07,-.015,t-.48,t+.48,y-.49,y+.49)
for e in (2.25,5.6,9.0,12.4,15.6):box(stone,e-.19,e+.19,-.15,-.02,51.83,59.75)
for name,(v,f) in data.items():
 me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update();me.materials.append(bpy.data.materials[name]);o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);o['957 candidate']=True
print('957 fixed native candidate materials and inferred sharp details',[(k,len(v[1])) for k,v in data.items()],flush=True)
