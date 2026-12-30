"""Read-only native source canopy topology and modeled grade separation.
No mutation, no inferred trunk, no render."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector,kdtree
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'west-tree-A1-expanded-clusters-private.json').open());Q=np.asarray(D['clusters'][0]['voxelCenters']);lo=Q.min(0);hi=Q.max(0)
o=bpy.data.objects['2004 third physically contiguous source canopy envelope'];V=np.array([list(o.matrix_world@v.co)for v in o.data.vertices]);N=len(V);parent=list(range(N));
def find(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for e in o.data.edges:
 a,b=map(find,e.vertices)
 if a!=b:parent[b]=a
parts=collections.defaultdict(list)
for i in range(N):parts[find(i)].append(i)
kd=kdtree.KDTree(N)
for i,v in enumerate(V):kd.insert(Vector(v),i)
kd.balance();near=[]
for j,q in enumerate(Q):
 co,i,d=kd.find(Vector(q));near.append(dict(index=j,component=find(i),nearestVertex=i,distanceM=float(d)))
matched=collections.Counter(a['component']for a in near if a['distanceM']<=.6);dep=bpy.context.evaluated_depsgraph_get()
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={a.name for a in c.objects if ok}
 for ch in c.children:r.update(vis(ch,ok))
 return r
names=vis(s.collection)
def ground(q):
 O=Vector(q);d=Vector((0,0,-1));remain=20
 for _ in range(30):
  hit,loc,n,ix,b,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not b.hide_render and b.name in names and b.name!=o.name:return dict(name=b.name,point=list(loc),distanceM=float(q[2]-loc.z))
  delta=(loc-O).length+.03;O=loc+d*.03;remain-=delta
  if remain<=0:return None
 return None
out=[]
for k,n in matched.most_common():
 ix=np.asarray(parts[k]);v=V[ix];local=v[(v[:,0]>=lo[0]-.6)&(v[:,0]<=hi[0]+.6)&(v[:,1]>=lo[1]-.6)&(v[:,1]<=hi[1]+.6)];
 if not len(local):continue
 sel=local[np.argsort(local[:,2])[:min(10,len(local))]];g=[ground(q)for q in sel];out.append(dict(component=k,vertices=len(ix),sourceNearCount=n,bounds=[v.min(0).tolist(),v.max(0).tolist()],localBounds=[local.min(0).tolist(),local.max(0).tolist()],lowestLocalGroundHits=g));print('component',k,'vertices',len(ix),'matched',n,'lowest local',round(float(local[:,2].min()),3),'ground',[(a['name'],round(a['distanceM'],2))if a else None for a in g],flush=True)
# All other render-visible local solid object bboxes in the subcanopy-to-ground interval;
# identity only; object bounds do not establish exact root contact.
other=[]
for a in s.objects:
 if a.type!='MESH' or a==o or a.hide_render or a.name not in names:continue
 bb=np.asarray([list(a.matrix_world@Vector(v))for v in a.bound_box]);l,h=bb.min(0),bb.max(0)
 if np.any(h[:2]<lo[:2]-.6)or np.any(l[:2]>hi[:2]+.6)or h[2]<-4.5or l[2]>lo[2]+.6:continue
 other.append(dict(name=a.name,bounds=[l.tolist(),h.tolist()],vertices=len(a.data.vertices)))
print('object',N,'components',len(parts),'near matched',sum(matched.values()),'other subcanopy overlap',[(a['name'])for a in other],flush=True)
(P/'west-tree-A1-expanded-native-topology-private.json').write_text(json.dumps(dict(totalVertices=N,components=len(parts),matchedComponents=out,sourceNearestVertices=near,otherSubcanopyBounds=other,limits='Mesh edge connected components; model ground first visible down hits from lowest local vertices, surface not source root. Other object bounds do not establish contact.'),indent=2))
