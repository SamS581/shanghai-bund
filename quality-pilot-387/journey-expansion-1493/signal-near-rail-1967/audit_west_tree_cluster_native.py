"""Exact frozen measured tree volumes versus native rendered-visible first depth.
No candidate geometry, light, or scene mutation. Ground probes are modeled, not observed trunks."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'west-street-tree-clusters-frozen-private.json').open());C=json.load((P/'west-no14-heritage-holdout-cameras-private.json').open());B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for a in c.children:r.update(vis(a,ok))
 return r
names=vis(s.collection);dep=bpy.context.evaluated_depsgraph_get()
def first(O,d,dist=140):
 O=Vector(O);d=Vector(d).normalized();remain=dist
 for _ in range(30):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not o.hide_render and o.name in names:
   name=o.name.lower();veg=any(k in name for k in ('canopy','foliage','tree','shrub','leaf','hedge','planting','vegetation'))
   return dict(name=o.name,point=list(loc),nativeVegetationNameGate=veg)
  delta=(loc-O).length+.03;O=loc+d*.03;remain-=delta
  if remain<=0:return None
 return None
out=[]
for cl in D['clusters']:
 Q=np.asarray(cl['voxelCenters']);rows=[]
 for c in C:
  O=B@np.array(c['cameraLocalM']);hits=[]
  for q in Q:
   r=q-O;depth=np.linalg.norm(r);h=first(O,r)
   delta=None if h is None else float(np.linalg.norm(np.array(h['point'])-O)-depth)
   status='missing-depth' if delta is None or delta>.6 else ('occluded' if delta<-.6 else ('same-depth-vegetation' if h['nativeVegetationNameGate'] else 'same-depth-other'))
   hits.append(dict(point=q.tolist(),hit=h,depthDeltaM=delta,status=status))
  counts=dict(collections.Counter(a['status']for a in hits));rows.append(dict(row=c['row'],counts=counts,hits=hits));print(cl['id'],c['row'],counts,flush=True)
 # ground first rendered hit from below measured canopy; not a claimed root.
 keys=sorted(set(map(tuple,np.floor(Q[:,:2]/.4).astype(int))));xy=(np.asarray(keys)+.5)*.4;ground=[]
 for x,y in xy:
  z=float(Q[:,2].min()-.3);h=first([x,y,z],[0,0,-1],dist=20);ground.append(dict(xy=[float(x),float(y)],hit=h))
 out.append(dict(id=cl['id'],views=rows,modeledGroundProbes=ground));print(cl['id'],'under-crown modeled hits',dict(collections.Counter(g['hit']['name']if g['hit']else 'miss'for g in ground)),flush=True)
(P/'west-tree-cluster-native-depth-audit-private.json').write_text(json.dumps(dict(clusters=out,limits='Sparse measured voxel center rays, no inferred trunk. +/-0.6m depth tolerance includes coarse 0.4m voxel and stereo uncertainty, native hidden_render skipped. Render-visible first depth may not represent transparency; name-only vegetation gate is conservative.'),indent=2))
