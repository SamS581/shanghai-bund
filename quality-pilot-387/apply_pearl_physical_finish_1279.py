"""Day-only physically shaded Pearl sphere finish on the existing 3D mesh.
Ray/world-space spherical UV is fixed to prior source-fit mesh centers.
Normal and radius gates strictly prevent touching adjoining columns,
unrelated city geometry or other lighting modes. Source photographs used
only to infer material detail, not as a whole-image backdrop."""
import bpy,os,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269';d=p/'physical-finish-1278';R=json.load(open(p/'pearl-registration-1275-private.json'));cent=np.asarray(R['centersXYZ']);rad=R['radiiM'];objs=[];gates=[];rows=[]
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def vec(n,l,op,a,b=None):
 q=n.new('ShaderNodeVectorMath');q.operation=op
 for i,z in enumerate([a,b]):
  if z is None:continue
  if isinstance(z,(list,tuple)):q.inputs[i].default_value=z
  else:l.new(z,q.inputs[i])
 return q
for ob in bpy.data.objects:
 if ob.type!='MESH' or not ob.name.startswith(('measured pearlLandmark','Pearl support','solid building','solid east context')) or not len(ob.data.vertices):continue
 xyz=np.asarray([ob.matrix_world@Vector(x) for x in ob.bound_box]);C=np.array([[x,-z,y] for x,y,z in cent]);lo=xyz.min(0);hi=xyz.max(0)
 if not any(np.all((c+r+1.5>=lo)&(c-r-1.5<=hi)) for c,r in zip(C,rad)):continue
 # Do not patch an arbitrary box that merely overlaps the sphere.
 V=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);cnt=[int((abs(np.linalg.norm(V-c,axis=1)-r)<1.25).sum()) for c,r in zip(C,rad)]
 if max(cnt)<24:continue
 obj=ob;obj.data=obj.data.copy();objs.append(obj);rows.append({'object':obj.name,'shellVertexCounts':cnt,'materialCount':len(obj.data.materials)})
 for j,old in enumerate(list(obj.data.materials)):
  if not old or not old.use_nodes:continue
  m=old.copy();m.name='1279 sphere gated '+obj.name+' '+old.name;obj.data.materials[j]=m;n=m.node_tree.nodes;l=m.node_tree.links;out=next((q for q in n if q.type=='OUTPUT_MATERIAL' and q.inputs['Surface'].is_linked),None)
  if not out:continue
  curr=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry')
  for i,(name,c,r) in enumerate(zip(['upper','lower'],C,rad)):
   if cnt[i]<24:continue
   D=vec(n,l,'SUBTRACT',geo.outputs['Position'],tuple(c));L=vec(n,l,'LENGTH',D.outputs['Vector']);N=vec(n,l,'NORMALIZE',D.outputs['Vector']);Sep=n.new('ShaderNodeSeparateXYZ');l.new(N.outputs['Vector'],Sep.inputs[0]);theta=sc(n,l,'ARCTAN2',sc(n,l,'MULTIPLY',Sep.outputs['Y'],-1.),Sep.outputs['X']);U=sc(n,l,'FRACT',sc(n,l,'DIVIDE',theta,2*math.pi));lat=sc(n,l,'ARCSINE',Sep.outputs['Z']);Vv=sc(n,l,'ADD',sc(n,l,'DIVIDE',lat,math.pi),.5);Uv=n.new('ShaderNodeCombineXYZ');l.new(U,Uv.inputs[0]);l.new(Vv,Uv.inputs[1])
   color=n.new('ShaderNodeTexImage');color.image=bpy.data.images.load(str(d/(name+'-diffuse.png')),check_existing=True);color.extension='REPEAT';l.new(Uv.outputs[0],color.inputs[0]);ORM=n.new('ShaderNodeTexImage');ORM.image=bpy.data.images.load(str(d/(name+'-orm.png')),check_existing=True);ORM.image.colorspace_settings.name='Non-Color';ORM.extension='REPEAT';l.new(Uv.outputs[0],ORM.inputs[0]);sep=n.new('ShaderNodeSeparateColor');l.new(ORM.outputs['Color'],sep.inputs[0]);bs=n.new('ShaderNodeBsdfPrincipled');l.new(color.outputs['Color'],bs.inputs['Base Color']);l.new(sep.outputs[1],bs.inputs['Roughness']);l.new(sep.outputs[2],bs.inputs['Metallic']);bs.inputs['Specular IOR Level'].default_value=.37
   # Actual shell only (including faceted approximation) and outward normals.
   diff=sc(n,l,'ABSOLUTE',sc(n,l,'SUBTRACT',L.outputs['Value'],float(r)))
   rg=sc(n,l,'MINIMUM',1.,sc(n,l,'MAXIMUM',0.,sc(n,l,'MULTIPLY',sc(n,l,'SUBTRACT',1.35,diff),2.)))
   dot=vec(n,l,'DOT_PRODUCT',N.outputs['Vector'],geo.outputs['Normal']);ng=sc(n,l,'MINIMUM',1.,sc(n,l,'MAXIMUM',0.,sc(n,l,'MULTIPLY',sc(n,l,'SUBTRACT',dot.outputs['Value'],.55),4.)))
   gate=n.new('ShaderNodeValue');gate.name='1279 day-only spherical finish';gate.outputs[0].default_value=0.;gates.append(gate);w=sc(n,l,'MULTIPLY',sc(n,l,'MULTIPLY',rg,ng),gate.outputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(curr,mix.inputs[1]);l.new(bs.outputs[0],mix.inputs[2]);curr=mix.outputs[0]
  l.new(curr,out.inputs['Surface'])
assert gates,'No actual existing sphere mesh evidence; do not substitute generic geometry'
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for g in gates:g.outputs[0].default_value=.90 if m=='day' and os.getenv('BUND_PEARL_FINISH','1')=='1' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'pearl-physical-finish-1279-scene-public.json').write_text(json.dumps({'objects':rows,'materialGates':len(gates),'mode':'day experimental only','limits':'Fixed UV positions evaluated on existing sphere normals and radius, old material preserved for unrelated surfaces and other lighting modes.'},indent=2));print('1279 sphere materials',rows,len(gates),flush=True)
