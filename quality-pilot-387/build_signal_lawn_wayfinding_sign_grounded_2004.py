"""Source-fitted physical wayfinding sign at the actual upper promenade,
including a bounded inferred lower metal support where visitors occlude the
original photographs. Use actual physical support; no floating foundation,
no text invented and no photo identities transferred."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-sign-plane-private.npz');G=np.load(R/'northern-lawn-landward-support-private.npz');top=Q['top'];right=Q['right'];w=float(Q['width']);h=float(G['height']);s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();C=np.load(R/'northern-lawn-landward-calibration-private.npz')['C'];route=C[44:62][:,[0,2]];a=route[:-1];d=route[1:]-a
p=top[[0,2]];t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);clear=float(np.min(np.linalg.norm(a+t[:,None]*d-p,axis=1)));assert clear>6
support=[]
for delta in (-w*.35,0,w*.35):
 x,y,z=top+right*delta;loc=Vector((x,-z,h+1))
 for _ in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=8)
  if not hit:break
  if o.type=='MESH'and n.z>.65 and 0<=i<len(o.data.polygons):
   mi=o.data.polygons[i].material_index;m=o.data.materials[mi]if mi<len(o.data.materials)else None
   if m and ('upper path' in o.name.lower()or 'upper promenade' in o.name.lower()or 'lawn' in o.name.lower())and h-1.1<l.z<h+.2:support.append(float(l.z));break
  loc=l+Vector((0,0,-.025))
assert len(support)==3 and np.ptp(support)<.08,('unverified upper path sign support',support)
base=float(np.median(support));height=top[1]-base;assert 1.5<height<3.1
# Source atlas is calibrated to existing turf-height bottom, not exact ground.
# Preserve that atlas's original vertical scale rather than stretching it.
out=np.cross(right,[0,1,0]);out/=np.linalg.norm(out)
if out@(C[54]-top)<0:out=-out
W=lambda p:tuple((p[0],-p[2],p[1]));V=[];F=[];mi=[];texface=[]
def corner(depth,u,z):
 p=top+right*w*u+out*depth;p[1]=z;return W(p)
def box(z0,z1,front):
 k=len(V)
 for depth in (.035,-.035):
  for side,z in [(-.5,z0),(.5,z0),(.5,z1),(-.5,z1)]:V.append(corner(depth,side,z))
 faces=[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
 for j,p in enumerate(faces):
  F.append(tuple(k+i for i in p));mi.append(0 if j==0 and front else 1)
  if j==0 and front:texface.append(len(F)-1)
if base<h-.02:box(base,h,False)
box(max(h,base),top[1],True)
mesh=bpy.data.meshes.new('2004 measured wayfinding panel and grounded support');mesh.from_pydata(V,[],F);mesh.update();o=bpy.data.objects.new('2004 source-measured grounded wayfinding sign',mesh);s.collection.objects.link(o)
front=bpy.data.materials.new('2004 private source-measured sign front');front.use_nodes=True;nt=front.node_tree;bs=nt.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.73;im=bpy.data.images.load(str(R/'northern-lawn-sign-front-atlas-private.png'),check_existing=False);im.pack();tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;nt.links.new(tex.outputs['Color'],bs.inputs['Base Color']);metal=bpy.data.materials.new('2004 slate metal sign lower support/back');metal.use_nodes=True;bs=metal.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.075,.085,.09,1);bs.inputs['Metallic'].default_value=.15;bs.inputs['Roughness'].default_value=.7;mesh.materials.append(front);mesh.materials.append(metal);mesh.polygons.foreach_set('material_index',np.array(mi,np.int32))
uv=mesh.uv_layers.new(name='actual rectified sign face');coords=[(0,0),(1,0),(1,1),(0,1)]
for f in texface:
 for j,i in enumerate(mesh.polygons[f].loop_indices):uv.data[i].uv=coords[j]
mode=sys.argv[-1];rep={'limits':'Measured three-view top corners and verified actual upper promenade support. Lower obscured panel/support inferred, preserved source atlas scale, no invented text.','widthM':w,'groundedHeightM':height,'sourceAtlasHeightM':float(top[1]-h),'rootSupportSamples':len(support),'rootHeightVariationM':float(np.ptp(support)),'minimumRouteClearanceM':clear,'thicknessM':.07}
(R/f'northern-lawn-sign-grounded-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-sign-grounded-2004-trial.blend'),compress=False)
