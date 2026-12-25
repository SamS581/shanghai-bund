"""Place the sharp, corroborated native flank texture on the real physical facade
plane (measured window axes). Preserve old day/night and non-observed faces.
Test visibility in independent exact-camera renders before selecting."""
import bpy,bmesh,math,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-front-646';r=json.load(open(d/'portico-fit-647-private.json'));k=json.load(open(d/'main-facade-656-report-private.json'));C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);e=k['normalOffsetM'];n0,n1=k['alongRangeM'];lo,hi=k['heightRangeM'];cb=Vector((C[0],-C[1],0));nb=Vector((N[0],-N[1],0));eb=Vector((E[0],-E[1],0));im=bpy.data.images.load(str(d/'main-facade-656-rgba.png'),check_existing=True);im.pack()
reports=[]
for part in [0,1]:
 o=bpy.data.objects[f'landmark 178407325 part {part}'];me=o.data;M=o.matrix_world.copy();inv=M.inverted();bm=bmesh.new();bm.from_mesh(me)
 for q in bm.verts:q.co=M@q.co
 # Cut only the two measured flanks and only the actual texture height band.
 for x in [n0,-10.35,10.35,n1]:bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=cb+nb*x,plane_no=nb)
 for y in [lo,hi]:bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=(0,0,y),plane_no=(0,0,1))
 patch=[];old_mats=list(me.materials);newmat={}
 for f in bm.faces:
  c=f.calc_center_median();nn=(c-cb).dot(nb)
  if n0+.001<nn<n1-.001 and abs(nn)>10.351 and lo+.001<c.z<hi-.001:
   patch.append(f)
 verts=set(v for f in patch for v in f.verts)
 # Move to measured masonry plane. Keep the tiny original two-layer offset.
 for v in verts:v.co+=eb*(e+.07*part-(v.co-cb).dot(eb))
 for f in patch:
  idx=f.material_index
  if idx not in newmat:
   old=old_mats[idx];ma=old.copy();ma.name=f'landmark 657 observed flank facade {part} original {idx}';me.materials.append(ma);newmat[idx]=len(me.materials)-1
   n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=nb
   def val(op,a,b):
    q=n.new('ShaderNodeMath');q.operation=op
    for i,v in enumerate([a,b]):
     if isinstance(v,(int,float)):q.inputs[i].default_value=v
     else:l.new(v,q.inputs[i])
    return q.outputs[0]
   sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');l.new(val('DIVIDE',val('SUBTRACT',dot.outputs['Value'],n0),n1-n0),comb.inputs[0]);l.new(val('DIVIDE',val('SUBTRACT',sep.outputs['Z'],lo),hi-lo),comb.inputs[1])
   t=n.new('ShaderNodeTexImage');t.image=im;t.extension='CLIP';t.interpolation='Linear';l.new(comb.outputs[0],t.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs[0]);mode=n.new('ShaderNodeValue');mode.name='657 native facade dusk';mode.outputs[0].default_value=0.;w=val('MULTIPLY',t.outputs['Alpha'],mode.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
  f.material_index=newmat[idx]
 for v in bm.verts:v.co=inv@v.co
 bm.to_mesh(me);bm.free();me.update();reports.append({'part':part,'flankFaces':len(patch),'adjustedVertices':len(verts),'materials':len(newmat)})
print('657',reports,flush=True)
if '--save657' in __import__('sys').argv:bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-657-hsbc-native-facade-candidate.blend'))
