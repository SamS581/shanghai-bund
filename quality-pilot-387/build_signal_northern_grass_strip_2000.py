"""Add short individually rooted blades only where source-consensus lawn
cells and actual physical grass terrain agree. No modification of paving,
route, or unverified shrub geometry. Blade heights/colors are inferred."""
import bpy,numpy as np,json,sys,math
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(R/'northern-grass-strip-private.npz');P=Q['points'];spacing=float(Q['spacing']);C=np.load(R/'northern-canopy-training-cameras-private.npz')['C'];route=C[44:62][:,[0,2]];a=route[:-1];d=route[1:]-a
rng=np.random.default_rng(2000)
V=[];F=[];Mi=[];count=0;accepted=[];matcounts={}
def pathdist(p):
 t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-p,axis=1)))
# Only actual grass surfaces of agreeing height, never other materials.
def hit(x,y,z):
 start=Vector((x,-z,y+3))
 for _ in range(25):
  h,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=8)
  if not h:return None
  if o.type=='MESH' and 0<=ix<len(o.data.polygons):
   mi=o.data.polygons[ix].material_index
   m=o.data.materials[mi] if mi<len(o.data.materials)else None
   if m and m.name.startswith('1718 grass')and n.z>.7 and abs(l.z-y)<.20:
    return l.z,m.name
  start=l+Vector((0,0,-.025))
 return None
for x,y,z in P:
 if pathdist(np.array([x,z]))<6:continue
 root=hit(x,y,z)
 if root is None:continue
 accepted.append([x,root[0],z]);matcounts[root[1]]=matcounts.get(root[1],0)+1
 # Modest manicured-turf blade density. Root sampled actual ground per blade.
 for _ in range(22):
  dx,dz=rng.uniform(-spacing*.48,spacing*.48,2);xx=x+dx;zz=z+dz
  q=hit(xx,y,zz)
  if q is None:continue
  hh=rng.uniform(.028,.075);w=rng.uniform(.0025,.006);phi=rng.uniform(0,2*np.pi);ux,uy=np.cos(phi),np.sin(phi);bend=rng.uniform(.006,.035);bx,by=-uy*bend,ux*bend
  iz=q[0]-.002;xx=float(xx);zz=float(-zz);n=len(V)
  V.extend([(xx-ux*w,zz-uy*w,iz),(xx+ux*w,zz+uy*w,iz),(xx+bx*.40+ux*w*.55,zz+by*.40+uy*w*.55,iz+hh*.58),(xx+bx*.40-ux*w*.55,zz+by*.40-uy*w*.55,iz+hh*.58),(xx+bx,zz+by,iz+hh)])
  F.extend([(n,n+1,n+2,n+3),(n+3,n+2,n+4)]);m=int(rng.integers(0,5));Mi.extend([m,m]);count+=1
assert count>1000
mesh=bpy.data.meshes.new('2000 source-constrained manicured lawn blade mesh');mesh.from_pydata(V,[],F);mesh.update()
o=bpy.data.objects.new('2000 source-constrained physical lawn blades',mesh);s.collection.objects.link(o)
# Linear albedo under physical scene lighting, not emitted dusk image color.
for j,base in enumerate([(0.055,.14,.018),(.073,.19,.027),(.044,.13,.013),(.093,.23,.034),(.039,.10,.012)]):
 m=bpy.data.materials.new(f'2000 short grass leaf albedo {j}');m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*base,1);n.inputs['Roughness'].default_value=.74;n.inputs['Subsurface Weight'].default_value=.018;mesh.materials.append(m)
mesh.polygons.foreach_set('material_index',np.array(Mi,np.int32))
mode=sys.argv[-1];rep={'limits':'Three-view consensus source grass footprint, actual rooted physical grass surfaces only; inferred blades, material colors and density. No walkway modification.','sourceCells':len(P),'retainedCells':len(accepted),'supportedLawnAreaM2':len(accepted)*spacing**2,'blades':count,'vertices':len(V),'faces':len(F),'minimumRouteClearanceM':float(min(pathdist(np.array([x,z]))for x,y,z in accepted)),'materialCounts':matcounts}
(R/f'northern-grass-blades-{mode}-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(R/f'northern-grass-accepted-{mode}-private.npz',points=np.array(accepted));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-northern-grass-2000-trial.blend'),compress=False)
