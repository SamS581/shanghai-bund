"""Bounded training-only material projection onto existing physical upper path.
Actual vertical ground ray audit verifies candidate plane; geometry, UVs and
existing material relief stay intact. Source-encoded color candidate only."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(strength=.65):
 D=json.load(open(R/'south-visible-deck-atlas-private.json'));center=np.array(D['center']);F=np.array(D['forward']);U=np.array(D['side']);L=float(D['length']);W=float(D['width']);x0=float(D['startAlong']);s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[];names=set()
 Q=np.load(R/'south-native-visible-deck-height-private.npz');Z=Q['height'];xs=Q['x'];ys=Q['y'];H,N=Z.shape;source='1792 connected graded photographic-pattern stone deck';testCount=0
 for j in range(0,H,4):
  for i in range(0,N,4):
   if not np.isfinite(Z[j,i]):continue
   xy=center+xs[i]*F+ys[j]*U;z=float(Z[j,i]);testCount+=1;pos=Vector((xy[0],xy[1],z+3));g=None
   for _ in range(35):
    ok,p,n,idx,o,ma=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=10)
    if not ok:break
    if n.z>.55 and o.name==source:g=(float(p.z),o.name);break
    pos=p+Vector((0,0,-.015))
   if g and abs(g[0]-z)<.05:names.add(g[1]);records.append(abs(g[0]-z))
 assert len(records)>.95*testCount and names,('selected visible deck geometry disagreement',len(records),testCount,names)
 im=bpy.data.images.load(str(R/'south-visible-deck-atlas-private.png'),check_existing=True);im.pack();mask=bpy.data.images.load(str(R/'south-visible-deck-mask-private.png'),check_existing=True);mask.colorspace_settings.name='Non-Color';mask.pack();copies={};slots=0
 for name in sorted(names):
  o=bpy.data.objects[name]
  for slot in o.material_slots:
   old=slot.material
   if not old or not old.use_nodes:continue
   key=old.name
   if key not in copies:
    m=old.copy();m.name=old.name+' localized physical photographic pavement';N,Lk=m.node_tree.nodes,m.node_tree.links;pr=[n for n in N if n.type=='BSDF_PRINCIPLED'];
    if not pr:continue
    geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(*center,0.);Lk.new(geo.outputs['Position'],sub.inputs[0]);
    def dot(v):
     n=N.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';n.inputs[1].default_value=(*v,0);Lk.new(sub.outputs['Vector'],n.inputs[0]);return n.outputs['Value']
    def math(op,a,b):
     n=N.new('ShaderNodeMath');n.operation=op
     for i,v in enumerate((a,b)):
      if isinstance(v,(float,int)):n.inputs[i].default_value=v
      else:Lk.new(v,n.inputs[i])
     return n.outputs[0]
    u=math('DIVIDE',math('SUBTRACT',dot(F),x0),L);v=math('SUBTRACT',1.,math('ADD',math('DIVIDE',dot(U),W),.5));uv=N.new('ShaderNodeCombineXYZ');Lk.new(u,uv.inputs['X']);Lk.new(v,uv.inputs['Y']);T=N.new('ShaderNodeTexImage');T.image=im;T.extension='CLIP';Lk.new(uv.outputs[0],T.inputs['Vector']);M=N.new('ShaderNodeTexImage');M.image=mask;M.extension='CLIP';Lk.new(uv.outputs[0],M.inputs['Vector']);fac=math('MULTIPLY',M.outputs['Color'],strength)
    for pp in pr:
     base=pp.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');Lk.new(fac,mix.inputs[0]);Lk.new(T.outputs['Color'],mix.inputs[2])
     if base.is_linked:Lk.new(base.links[0].from_socket,mix.inputs[1])
     else:mix.inputs[1].default_value=base.default_value
     Lk.new(mix.outputs[0],base)
    copies[key]=m
   slot.link='OBJECT';slot.material=copies[key];slots+=1
 assert slots>0
 return dict(probes=testCount,physicalMatchedProbes=len(records),medianPhysicalResidualM=float(np.median(records)),maxPhysicalResidualM=float(np.max(records)),groundObjects=len(names),changedSlots=slots,sourceSupportedAreaM2=D['supportedAreaM2'],strength=strength,geometryChanged=False,limits='Bounded source-encoded color blended into actual visible deck materials; physical roughness/relief retained.')
