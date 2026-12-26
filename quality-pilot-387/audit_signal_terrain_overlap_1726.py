"""Find coplanar competing terrain triangles and near-ray self occlusion in
black versus bright lower street pixels; no scene edits."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-lower-dark-audit-1725';O=J/'signal-lower-overlap-audit-1726';O.mkdir(exist_ok=True)
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();o=bpy.data.objects['1656 continuous graded mapped terrain'];m=o.data;m.calc_loop_triangles();V=np.array([o.matrix_world@v.co for v in m.vertices]);V=V[:,[0,2,1]]*[1,1,-1];F=np.array([p.vertices[:]for p in m.loop_triangles]);PF=np.array([p.polygon_index for p in m.loop_triangles]);T=V[F];M=np.array([m.polygons[i].material_index for i in PF])
# Store exact current triangle and vertex buffers for deterministic clipping/surface audits (geometry only).
np.savez_compressed(O/'terrain-triangle-data.npz',V=V,F=F,face=PF,material=M)
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return [float(v[0]),float(v[2]),-float(v[1])]
def ray(o,d,dist=.1):
 h,p,n,i,ob,mat=s.ray_cast(dg,o,d.normalized(),distance=dist)
 if not h:return None
 return {'object':ob.name,'distance':float((p-o).length),'position':local(p),'face':int(i)}
q=json.load(open(A/'lower-dark-audit-public.json'));res={'terrainVertices':len(V),'terrainTriangles':len(F),'materials':[m.name for m in o.data.materials],'matrixWorld':[list(a)for a in o.matrix_world],'rows':[]}
xy=T[:,:,[0,2]];aa=xy[:,0,:];bb=xy[:,1,:]-aa;cc=xy[:,2,:]-aa;den=bb[:,0]*cc[:,1]-bb[:,1]*cc[:,0]
for row in q['rows']:
 p=np.array(row['firstHit']['position']);d=p[[0,2]]-aa;u=np.divide(d[:,0]*cc[:,1]-d[:,1]*cc[:,0],den,out=np.zeros(len(T)),where=np.abs(den)>1e-15);v=np.divide(bb[:,0]*d[:,1]-bb[:,1]*d[:,0],den,out=np.zeros(len(T)),where=np.abs(den)>1e-15);ok=(np.abs(den)>1e-15)&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
 y=T[:,0,1]+u*(T[:,1,1]-T[:,0,1])+v*(T[:,2,1]-T[:,0,1]);idx=np.where(ok)[0]
 near=[{'poly':int(PF[i]),'tri':int(i),'Y':float(y[i]),'deltaY':float(y[i]-p[1]),'material':o.data.materials[M[i]].name,'vertices':T[i].tolist()}for i in idx if abs(y[i]-p[1])<.3]
 pp=w(p);rays=[]
 for z in [1e-7,1e-6,1e-5,1e-4,.001,.005,.01,.03]:
  for dr in [Vector((0,0,1)),Vector((-.60,-.12,.79)).normalized()]:
   rays.append({'offset':z,'dir':local(dr),'hit':ray(pp+Vector((0,0,z)),dr)})
 res['rows'].append({'label':row['label'],'position':p.tolist(),'firstHit':row['firstHit'],'geometryAtXZ':near,'microUp':rays})
(O/'terrain-overlap-audit-public.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)
