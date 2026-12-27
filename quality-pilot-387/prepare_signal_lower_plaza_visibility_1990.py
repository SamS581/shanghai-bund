"""Actual current lower-plaza material footprint and conservative source ray visibility.
Candidate alternative height is a photometric diagnostic, never selected as measured geometry.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];G=np.load(O/'lower-plaza-coarse-sweep-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
rows=[62,63,65,67,68];spacing=.20
xx,zz=np.meshgrid(np.arange(G['gridX'].min(),G['gridX'].max()+.0001,spacing),np.arange(G['gridZ'].min(),G['gridZ'].max()+.0001,spacing));shape=xx.shape;X=xx.ravel();Z=zz.ravel();N=len(X)
def w(v):return Vector((v[0],-v[2],v[1]))
matcache={}
def mat(o,ix):
 if o.name not in matcache:
  ob=o.evaluated_get(deps);indices=np.empty(len(ob.data.polygons),dtype=np.int32);ob.data.polygons.foreach_get('material_index',indices);names=[m.name for m in ob.data.materials];matcache[o.name]=(indices,names)
 indices,names=matcache[o.name];return names[indices[ix]] if ix>=0 and ix<len(indices) and indices[ix]<len(names) else ''
height=np.full(N,np.nan,np.float32);kind=np.zeros(N,np.uint8);coarse_materials={}
# First directly audit lower stone on the physical scene. No plaza extension
# or new navigation geometry; use the current walkable ground.
for j,(x,z) in enumerate(zip(X,Z)):
 start=w([x,-2.7,z]);hit,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=8)
 if not hit or n.z<.8:continue
 m=mat(o,ix)
 k=next((k+1 for k,v in enumerate(['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land'])if v in m),0)
 if not k:continue
 height[j]=l.z;kind[j]=k;coarse_materials[m]=coarse_materials.get(m,0)+1
print('ACTUAL GROUND RAYS',int((kind>0).sum()),'of',N,flush=True)
P=np.c_[X,height,Z];flat=np.c_[X,np.full(N,float(G['height'])),Z];eligible=kind>0
# Test projective ray visibility at both geometry choices. Restrict to
# actual source image bounds and lower plaza model material footprint.
vis=np.zeros((2,len(rows),N),bool)
for a,points in enumerate([P,flat]):
 for b,i in enumerate(rows):
  V=(points-C[i])@A.T;uv=V@K.T;uv=uv[:,:2]/uv[:,2:3];ok=eligible&(V[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<1800)&(uv[:,1]>=0)&(uv[:,1]<1200)
  # Can exclude source mask at this stage with a nearest-pixel image lookup.
  mask_path=O/f'lower-plaza-training{i}-mask-private.png';im=bpy.data.images.load(str(mask_path));a0=np.empty(1800*1200*4,np.float32);im.pixels.foreach_get(a0);mask=a0.reshape(1200,1800,4)[::-1,:,0]>.5;bpy.data.images.remove(im)
  ids=np.nonzero(ok)[0];p=np.floor(uv[ids]).astype(int);ids=ids[mask[p[:,1],p[:,0]]]
  for j in ids:
   start=w(C[i]);target=w(points[j]);d=target-start;dist=d.length
   hit,l,n,ix,o,ma=s.ray_cast(deps,start,d.normalized(),distance=max(0.,dist-.07))
   if not hit:vis[a,b,j]=True;continue
   # Ground surface itself is not an occluder at the intended point.
   if (target-l).length<.23 and n.z>.75 and any(v in mat(o,ix) for v in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land']):vis[a,b,j]=True
  print('mode',a,'training',i,'candidate rays',len(ids),'visible',int(vis[a,b].sum()),flush=True)
np.savez_compressed(O/'lower-plaza-visibility-native-private.npz',gridX=xx,gridZ=zz,actualHeight=height.reshape(shape),materialKind=kind.reshape(shape),alternateHeight=float(G['height']),visibility=vis.reshape((2,len(rows),*shape)),rows=rows,spacing=spacing)
r={'limits':'Current model material footprint; exact ray occlusion for actual surface and separately inferred photometric alternative. Unknown or obstructed samples remain excluded. Does not verify alternate geometry.','spacingM':spacing,'gridCells':int(N),'currentMaterialGroundSamples':int(eligible.sum()),'groundAreaM2':float(eligible.sum()*spacing**2),'materialCounts':coarse_materials,'visibilityCounts':vis.sum(2).tolist()}
(O/'lower-plaza-visibility-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
