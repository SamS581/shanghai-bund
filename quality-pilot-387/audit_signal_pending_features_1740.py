"""One read-only compact scene geometry audit for outstanding west-shore candidates.
Export exact represented upper path triangles for clipping alternatives; no scene edits."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector,kdtree
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-local-geometry-audit-1740';O.mkdir(exist_ok=True)
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();obj=bpy.data.objects['1656 upper path scoped to fitted landward edge']
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def source(v):return np.array([v[0],v[2],-v[1]])
def vertices(o):
 q=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',q);q=q.reshape(-1,3)
 T=np.asarray(o.matrix_world,float);q=q@T[:3,:3].T+T[:3,3];return q[:,[0,2,1]]*[1,1,-1]
V=vertices(obj);obj.data.calc_loop_triangles();F=np.array([p.vertices[:] for p in obj.data.loop_triangles]);materials=np.array([obj.data.polygons[p.polygon_index].material_index for p in obj.data.loop_triangles])
U=J/'signal-upper-path-geometry-1725';U.mkdir(exist_ok=True);np.savez_compressed(U/'upper-path-triangles.npz',V=V,F=F,M=materials)
(U/'upper-path-public.json').write_text(json.dumps({'name':obj.name,'vertices':len(V),'triangles':len(F),'bounds':[V.min(0).tolist(),V.max(0).tolist()],'frame':'Local XYZ metres; current represented physical mesh, not surveyed or certified public access.'},indent=2))
def ray(x,z,y0=4):
 h,g,n,idx,ob,T=s.ray_cast(dg,w([x,y0,z]),Vector((0,0,-1)),distance=20)
 if h:return {'object':ob.name,'y':float(g.z),'normal':source(n).tolist(),'face':int(idx)}
 return None
rep={'limits':'Current modeled scene surfaces, not actual survey. No geometry edits or collision certification.','lanternSupports':{},'stairCavityCurrentRays':[],'autumnCurrentOverlap':[]}
for name,x,z in [('C',202.33333,508.13269),('D',207.01057,514.39475)]:
 pts=[(x,z)]+[(x+.35*np.cos(t),z+.35*np.sin(t))for t in np.linspace(0,2*np.pi,8,endpoint=False)]
 rep['lanternSupports'][name]={'axisXZ':[x,z],'currentFloorRays':[{'xz':[float(xx),float(zz)],'hit':ray(xx,zz)}for xx,zz in pts]}
A=J/'signal-upper-paving-material-1735';fr=json.load(open(A/'owner-material-public-metadata.json'))['worldFrame'];o=np.array(fr['originXZ']);a=np.array(fr['alongSouthAxisXZ']);c=np.array(fr['crossRiverAxisXZ'])
for u in [7.6,9,10.6,12.3,14,15.7,18,22,25.1]:
 for t in [-4.3,-3.3,-2.,-.3,1.3]:
  x,z=o+u*a+t*c
  rep['stairCavityCurrentRays'].append({'local':[u,t],'xz':[float(x),float(z)],'top':ray(x,z)})
A=J/'signal-north-roadside-saplings-candidate';P=np.load(A/'autumn-supported-voxels-private.npz')['P'];names=('tree','canopy','foliage','leaves','leaf','sapling','crown','hedge','planting','branch','trunk')
existing=[o for o in s.objects if o.type=='MESH'and not o.hide_render and any(k in o.name.lower()for k in names)]
for i in [1,2,3]:
 d=np.load(A/f'autumn-leaves-component{i}-unselected.npz');v=d['V'];lo=v.min(0);hi=v.max(0);pv=P[np.all((P>=lo)&(P<=hi),axis=1)];points=[];found=[]
 for ob in existing:
  b=np.array([source(ob.matrix_world@Vector(p)) for p in ob.bound_box])
  if not np.all((b.max(0)>=lo-1)&(b.min(0)<=hi+1)):continue
  q=vertices(ob);q=q[np.all((q>=lo-1)&(q<=hi+1),axis=1)]
  if len(q):points.append(q);found.append({'object':ob.name,'verticesNear':len(q)})
 near=0
 if points:
  Q=np.concatenate(points);k=kdtree.KDTree(len(Q))
  for j,q in enumerate(Q):k.insert(tuple(q),j)
  k.balance();near=sum(k.find(tuple(q))[2]<.55 for q in pv)
 center=np.median(pv,0);rep['autumnCurrentOverlap'].append({'component':i,'voxels':len(pv),'nearExistingFraction':near/max(len(pv),1),'existingObjects':found,'groundOrExistingVerticalHit':ray(center[0],center[2],center[1]+1)})
(O/'pending-features-geometry-audit-public.json').write_text(json.dumps(rep,indent=2))
# Exact disconnected footprint proxy audit only, no deletion.
soho=runpy.run_path(str(J/'signal-bund-soho-context-candidate/isolate_proxy.py'))['result']
(O/'soho-proxy-audit-public.json').write_text(json.dumps({k:v for k,v in soho.items()if k not in ('face_indices','vertex_indices')},indent=2))
print('exact upper path',len(V),len(F),'SOHO',soho['status'],flush=True)
