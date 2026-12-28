"""Read-only local receiver check for a source-triangulated missing scenic
lantern. Ray cast actual nearby deck, retaining wall and existing fixtures."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
q=json.loads((R/'mid-right-lamp-native-fit-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);p=W(q['footOnPlinth']['position']);s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def ray(x,y):
 loc=Vector((x,y,p[2]+3));out=[]
 for _ in range(25):
  ok,l,n,i,o,mat=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=20)
  if not ok:break
  out.append([o.name,float(l.z),float(n.z)])
  loc=l+Vector((0,0,-.015))
 return out
grid=[]
for dy in np.linspace(-1.3,1.3,11):
 for dx in np.linspace(-1.25,1.0,10):grid.append(dict(dx=float(dx),dy=float(dy),hits=ray(p[0]+dx,p[1]+dy)))
# Intersect old retaining components by local spatial scope, not labels alone.
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];V=np.array([tuple(old.matrix_world@v.co) for v in old.data.vertices]);walls=[]
for f in old.data.polygons:
 if 'retaining wall' not in old.data.materials[f.material_index].name:continue
 pts=V[list(f.vertices)];lo=pts.min(0);hi=pts.max(0)
 if hi[1]<p[1]-1.5 or lo[1]>p[1]+1.5 or hi[0]<p[0]-2 or lo[0]>p[0]+2:continue
 walls.append(dict(face=f.index,min=lo.tolist(),max=hi.tolist()))
near=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('lamp','lantern','pole-shade','pier')):continue
 b=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lo=b.min(0);hi=b.max(0)
 xy=np.clip(p[:2],lo[:2],hi[:2]);dist=float(np.linalg.norm(xy-p[:2]))
 if dist<12:near.append(dict(name=o.name,min=lo.tolist(),max=hi.tolist(),horizontalDistanceM=dist))
(R/'mid-right-pier-receiver-actual-private.json').write_text(json.dumps(dict(grid=grid,walls=walls,near=near),indent=2))
for dx in np.linspace(-1.25,1.0,10):
 v=[r for r in grid if abs(r['dx']-dx)<1e-8];z=[h[1] for r in v for h in r['hits'] if h[2]>.65 and 'upper path' in h[0]]
 print('COLUMN',dx,'deck support',len(z),'/',len(v),'span', [min(z),max(z)] if z else None)
print('WALL',len(walls),'NEAR',[(r['name'],r['horizontalDistanceM']) for r in near],flush=True)
