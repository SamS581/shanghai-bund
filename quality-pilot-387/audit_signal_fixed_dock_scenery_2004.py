"""Read-only local current-scene visibility and physical receiver audit of
source-constrained static dock scenery. No navigation or ferry actions."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';q=json.loads((R/'fixed-dock-physical-front-fit-private.json').read_text());r=json.loads((R/'fixed-dock-blue-roof-fit-private.json').read_text())
W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);P=np.array([W(p) for p in list(q['points'].values())+[r['ridgeLeft'],r['ridgeRight']]]);lo=P.min(0)-[4,4,8];hi=P.max(0)+[4,4,6];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();rows=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 b=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lb,ub=b.min(0),b.max(0)
 if np.any(ub<lo)or np.any(lb>hi):continue
 # Exclude giant terrain from costly full vertex inventory (ray audit handles it).
 if len(o.data.vertices)>250000:continue
 v=np.array([tuple(o.matrix_world@x.co)for x in o.data.vertices]);near=np.all((v>=lo)&(v<=hi),axis=1);cnt=int(near.sum())
 if cnt==0:continue
 rows.append(dict(name=o.name,localVertices=cnt,meshVertices=len(v),faces=len(o.data.polygons),boundsMin=lb.tolist(),boundsMax=ub.tolist(),materials=[m.name for m in o.data.materials if m]))
a,b=[W(q['points'][k])for k in ('trussLeftLower','trussRightLower')];u=b-a;u[2]=0;u/=np.linalg.norm(u);v=np.array([-u[1],u[0],0.]);hits=[]
for t in np.linspace(0,1,16):
 p=a+t*(b-a)
 for d in (-4,-3,-2,-1,0,1,2,3,4):
  pos=p+d*v;u0=Vector((pos[0],pos[1],pos[2]+12));rs=[]
  for _ in range(25):
   ok,l,n,i,o,mat=s.ray_cast(deps,u0,Vector((0,0,-1)),distance=25)
   if not ok:break
   rs.append(dict(object=o.name,z=float(l.z),upNormal=float(n.z)))
   u0=l+Vector((0,0,-.015))
  hits.append(dict(t=float(t),offset=d,point=pos.tolist(),hits=rs))
(R/'fixed-dock-scenery-receiver-private.json').write_text(json.dumps(dict(bounds=[lo.tolist(),hi.tolist()],objects=rows,receivers=hits),indent=2))
for x in rows:print(x['name'],x['localVertices'],x['meshVertices'],x['boundsMin'],x['boundsMax'],x['materials'],flush=True)
for t in (0.,1.):
 print('END',t,[(x['offset'],x['hits'][:3])for x in hits if x['t']==t],flush=True)
