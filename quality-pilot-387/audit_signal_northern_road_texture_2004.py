"""Current mapped physical road surface, training image road masks and
occlusion-aware native color candidate. Do not alter the scene."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=json.loads((R/'northern-road-training-polygons-private.json').read_text());rows=sorted(map(int,D['polygons']));polys=[np.array(D['polygons'][str(i)]) for i in rows];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
def kind(mat):
 if not mat:return 0
 if any(a in mat for a in ('mapped carriageway micro-asphalt','physically worn white road marking')):return 2
 if any(a in mat for a in ('inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid','1992 lower plaza inferred physical extension','1992 worn curb stone','upper deck granite')):return 1
 return 0
V=[];faces=[];labels=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 tags=[kind(m.name if m else '')for m in o.data.materials]
 if not any(tags):continue
 me=o.evaluated_get(deps).data;me.calc_loop_triangles();off=len(V);V.extend([o.matrix_world@v.co for v in me.vertices])
 for tr in me.loop_triangles:
  k=tags[tr.material_index]if tr.material_index<len(tags)else 0
  if k:faces.append(tuple(off+j for j in tr.vertices));labels.append(k)
tree=BVHTree.FromPolygons(V,faces,all_triangles=True);labels=np.array(labels)
xmin,xmax,zmin,zmax=D['candidateWorldBoundsApprox'];sp=.16;X,Z=np.meshgrid(np.arange(xmin,xmax,sp),np.arange(zmin,zmax,sp));Y=np.full(X.shape,np.nan);road=np.zeros(X.shape,bool);visibility=np.zeros((len(rows),*X.shape),bool);uvs=np.full((len(rows),*X.shape,2),np.nan,np.float32)
def inside(p,poly):
 x,y=p;inside=False
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  if ((a[1]>y)!=(b[1]>y)) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:inside=not inside
 return inside
for ii,jj in np.ndindex(X.shape):
 x,z=X[ii,jj],Z[ii,jj];l,n,k,_=tree.ray_cast(w([x,2.5,z]),Vector((0,0,-1)),20)
 if l is None or n.z<.75 or labels[k]!=2:continue
 y=l.z;P=np.array([x,y+.025,z]);hits=[]
 for a,i in enumerate(rows):
  q=(P-C[i])@A.T
  if q[2]<.1:continue
  uv=q[:2]/q[2]*K[0,0]+K[:2,2]
  if inside(uv,polys[a]):hits.append((a,i,uv))
 if len(hits)<2:continue
 Y[ii,jj]=y;road[ii,jj]=True
 for a,i,uv in hits:
  cam=w(C[i]);target=w(P);ray=target-cam;hit,h,n,ix,o,ma=s.ray_cast(deps,cam,ray.normalized(),distance=max(0,ray.length-.045))
  if not hit:visibility[a,ii,jj]=True;uvs[a,ii,jj]=uv
  elif (h-target).length<.12:visibility[a,ii,jj]=True;uvs[a,ii,jj]=uv
np.savez_compressed(R/'northern-road-training-ground-private.npz',X=X,Y=Y,Z=Z,road=road,visibility=visibility,uvs=uvs,rows=rows,spacing=sp)
rep={'gridSamples':int(X.size),'sourceRoadMaskAndPhysicalRoadCells':int(road.sum()),'sourceRoadAreaM2':float(road.sum()*sp**2),'multiViewSceneClearCells':int((visibility.sum(0)>=2).sum()),'limits':'Approximate manually scoped real roadway polygons, current physical scene ground BVH and line-of-sight gate. No color or geometry yet selected.'}
print(rep,flush=True);(R/'northern-road-training-ground-public.json').write_text(json.dumps(rep,indent=2))
