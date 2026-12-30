"""Exact frozen measured tree volumes versus native rendered-visible first depth.
No candidate geometry, light, or scene mutation. Ground probes are modeled, not observed trunks."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'west-tree-A1-expanded-clusters-private.json').open());C=json.load((P/'west-no14-heritage-holdout-cameras-private.json').open());B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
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
Q=np.asarray(D['clusters'][0]['voxelCenters']);lo=Q.min(0);hi=Q.max(0);objs=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render or o.name not in names:continue
 name=o.name.lower()
 if not any(k in name for k in ('canopy','foliage','tree','shrub','leaf','hedge','planting','vegetation','trunk','branch')):continue
 bb=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);a,b=bb.min(0),bb.max(0)
 if np.any(b[:2]<lo[:2]-3)or np.any(a[:2]>hi[:2]+3):continue
 objs.append(dict(name=o.name,bounds=[a.tolist(),b.tolist()],vertices=len(o.data.vertices),materials=[m.name for m in o.data.materials if m]));print(o.name,np.round(a,2),np.round(b,2),flush=True)
# Even deterministic selection from lexically sorted frozen voxel keys.
idx=np.linspace(0,len(Q)-1,180,dtype=int);out=[]
for c in C:
 O=B@np.array(c['cameraLocalM']);hits=[]
 for j in idx:
  q=Q[j];r=q-O;depth=np.linalg.norm(r);h=first(O,r);delta=None if h is None else float(np.linalg.norm(np.array(h['point'])-O)-depth);status='missing-depth' if delta is None or delta>.6 else ('occluded' if delta<-.6 else ('same-depth-vegetation' if h['nativeVegetationNameGate'] else 'same-depth-other'));hits.append(dict(index=int(j),point=q.tolist(),hit=h,depthDeltaM=delta,status=status))
 counts=dict(collections.Counter(a['status']for a in hits));out.append(dict(row=c['row'],counts=counts,hits=hits));print(c['row'],counts,dict(collections.Counter(a['hit']['name']if a['hit']else 'miss'for a in hits)),flush=True)
(P/'west-tree-A1-expanded-native-root-audit-private.json').write_text(json.dumps(dict(objects=objs,views=out,limits='Existing rendered-visible vegetation-object bounds and deterministic 180/916 expanded measured voxel center rays; object bounds overlap not actual physical attachment. No inferred root, no mutation.'),indent=2))
