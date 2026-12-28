"""Read-only local physical geometry audit around the independently
triangulated curved upper guard. Identify existing rail components without
guessing deletions and inspect actual walking deck support."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();W=lambda p:np.array([p[0],-p[2],p[1]]);xyz={n:W(r['point']) for n,r in fit.items()};points=np.array(list(xyz.values()));lo=points.min(0)-[3,3,2];hi=points.max(0)+[3,3,2]
rows=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render: continue
 n=o.name.lower()
 if not any(k in n for k in ('rail','parapet','seawall','guard','fence','promenade','deck','plaza','pier','stair','coping')):continue
 b=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lb,ub=b.min(0),b.max(0)
 if np.any(ub<lo)or np.any(lb>hi):continue
 # vertex overlap distinguishes huge groups with irrelevant bounding box
 vv=np.asarray([tuple(o.matrix_world@v.co)for v in o.data.vertices]);near=np.all((vv>=lo)&(vv<=hi),axis=1);cnt=int(near.sum())
 if cnt==0: continue
 rows.append({'name':o.name,'vertices':len(vv),'localVertices':cnt,'boundsMin':lb.tolist(),'boundsMax':ub.tolist(),'materials':[m.name for m in o.data.materials if m]})
support=[]
for name,pt in xyz.items():
 for dx,dy in [(0,0),(-.25,0),(-.6,0),(-1.0,0),(.25,0)]:
  loc=Vector((pt[0]+dx,pt[1]+dy,pt[2]+2));hits=[]
  for j in range(20):
   hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
   if not hit:break
   hits.append({'object':o.name,'z':float(l.z),'upNormal':float(n.z)})
   loc=l+Vector((0,0,-.015))
  support.append({'feature':name,'offset':[dx,dy],'hits':hits[:8]})
rep={'bounds':[lo.tolist(),hi.tolist()],'objects':rows,'supports':support};(R/'mid-balcony-curved-rail-receiver-audit-private.json').write_text(json.dumps(rep,indent=2));print('local meshes',[(x['name'],x['localVertices'],x['vertices'])for x in rows],flush=True);print('support examples',[(x['feature'],x['offset'],[(y['object'],round(y['z'],2))for y in x['hits'][:3]]) for x in support if x['offset']==[-.6,0]],flush=True)
