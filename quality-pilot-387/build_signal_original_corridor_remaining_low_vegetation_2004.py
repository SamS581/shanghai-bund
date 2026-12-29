"""Source-constrained low vegetation mounds with shared explicit 3D leaves.
Actual ground ray anchoring; inferred root and volume, no exact species.
Source palette per mound, no geometry in unsupported continuous gaps."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-remaining-low-vegetation-layout-private.json'));rng=np.random.default_rng(1240);s=bpy.context.scene
 mat=bpy.data.materials.new('2004 remaining inferred matte dense shrub leaf shading');mat.use_nodes=True;nt=mat.node_tree;N,L=nt.nodes,nt.links;P=N.get('Principled BSDF');P.inputs['Roughness'].default_value=.68;A=N.new('ShaderNodeVertexColor');A.layer_name='Leaf shade variation';I=N.new('ShaderNodeObjectInfo');M=N.new('ShaderNodeMixRGB');M.blend_type='MULTIPLY';M.inputs[0].default_value=1.;L.new(A.outputs['Color'],M.inputs[1]);L.new(I.outputs['Color'],M.inputs[2]);L.new(M.outputs[0],P.inputs['Base Color']);P.inputs['Emission Strength'].default_value=0.  # Leaves are diffuse reflectors, not millions of emissive light-tree primitives.
 prototypes=[];n=2600
 for i in range(3):
  xyz=rng.normal(size=(n,3));xyz/=np.linalg.norm(xyz,axis=1,keepdims=True);rho=rng.uniform(.65,1.04,n);rough=1+.09*np.sin(8*xyz[:,0]+4*xyz[:,2])*np.cos(5*xyz[:,1]);p=xyz*rho[:,None]*rough[:,None];p[:,2]=p[:,2]*.49+.51
  direction=rng.normal(size=(n,3));direction/=np.linalg.norm(direction,axis=1,keepdims=True);normal=rng.normal(size=(n,3));normal-=direction*(direction*normal).sum(1)[:,None];normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-5);cross=np.cross(direction,normal);length=rng.uniform(.075,.15,n)[:,None];width=rng.uniform(.04,.075,n)[:,None]
  v=np.stack([p-direction*length*.52,p-direction*length*.09+cross*width*.49,p+direction*length*.48,p-direction*length*.09-cross*width*.49,p+normal*.011],1).reshape(-1,3);v[:,2]=v[:,2].clip(0,1.085);F=(np.arange(n)[:,None,None]*5+np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])[None,:,:]).reshape(-1,3)
  m=bpy.data.meshes.new(f'2004 shared low foliage mound variant {i}');m.from_pydata(v.tolist(),[],F.tolist());m.update();a=m.color_attributes.new(name='Leaf shade variation',type='FLOAT_COLOR',domain='POINT');v0=rng.uniform(.55,1.65,n);col=np.repeat(np.c_[v0,v0,v0,np.ones(n)],5,axis=0).astype(np.float32);a.data.foreach_set('color',col.ravel());m.materials.append(mat);prototypes.append(m)
 group=bpy.data.collections.new('2004 remaining source supported approximate low planting');s.collection.children.link(group);bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();placed=[];skips=[]
 for i,d in enumerate(D):
  x,y=d['centerXY'];p=Vector((x,y,d['sourceBottomZ']-.04));ground=None
  for _ in range(10):
   hit,l,no,ix,o,M=s.ray_cast(dep,p,Vector((0,0,-1)),distance=9.)
   if not hit:break
   name=o.name.lower()
   if no.z>.65 and any(k in name for k in ('ground','terrain','paving','plaza','grass','sidewalk','road','street','deck')) and not any(k in name for k in ('leaf','foliage','canopy','wall','building','roof','tree','visitor','rail','water')):
    ground=float(l.z);break
   p=l+Vector((0,0,-.025))
  if ground is None or not .28<d['sourceTopZ']-ground<4.2:
   skips.append(i);continue
  height=float(d['sourceTopZ']+.12-ground);o=bpy.data.objects.new(f'2004 remaining low vegetation inferred mound {i:03d}',prototypes[i%3]);group.objects.link(o);o.location=(x,y,ground);o.rotation_euler.z=float(np.arctan2(d['along'][1],d['along'][0]));o.scale=(*d['radiiM'],height)
  rgb=np.asarray(d['colorSRGB']);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);o.color=(*np.clip(linear*3.0,.008,.28),1.)
  placed.append(dict(index=i,heightM=height,sourceCells=d['sourceCells'],sourceColorSupport=d['colorSupport']))
 bpy.context.view_layer.update();return dict(candidates=len(D),grounded=len(placed),skipped=len(skips),sourceCellSupports=sum(q['sourceCells']for q in placed),sharedMeshVariants=len(prototypes),leafGeometryPerVariant=n,limits='Source-supported low vegetation with inferred rounded mounds and roots, CC0/original explicit leaf forms, actual terrain anchoring.')
