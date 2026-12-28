"""Read-only per-material actual Signal Tower mesh plane diagnostics.
Source plane coordinates identify the rectangular striped annex, while
preserving the adjacent curved tower and other walls."""
import bpy,numpy as np,json,collections
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');center,U,N=Q['centerXZ'],Q['uDirection'],Q['normal'];o=bpy.data.objects['1651 Signal Tower source-constrained'];m=o.data;W=np.array([list(o.matrix_world@v.co)for v in m.vertices]);P=W[:,[0,2,1]];P[:,2]*=-1;u=(P[:,[0,2]]-center)@U;d=(P[:,[0,2]]-center)@N;y=P[:,1];records=[];allgroups=collections.defaultdict(list)
normalTransform=o.matrix_world.to_3x3().inverted().transposed()
for p in m.polygons:
 vs=np.array(p.vertices);u0,u1=float(u[vs].min()),float(u[vs].max());y0,y1=float(y[vs].min()),float(y[vs].max());dd=float(np.median(d[vs]));wn=normalTransform@p.normal;wn.normalize();nn=np.array([wn.x,wn.z,-wn.y]);dot=float(nn[[0,2]]@N);mat=m.materials[p.material_index].name if m.materials[p.material_index]else ''
 if u1<-7.5 or u0>4 or y1<-5.3 or y0>5.3 or abs(dd)>2.5:continue
 rec={'index':p.index,'material':mat,'u0':u0,'u1':u1,'y0':y0,'y1':y1,'medianPlaneDistanceM':dd,'normalDotSourcePlane':dot,'area':float(p.area),'vertices':vs.tolist()};records.append(rec)
 if abs(dot)>.75:allgroups[(mat,round(dd/.1)*.1)].append(rec)
pub=[]
for (mat,d),v in sorted(allgroups.items(),key=lambda k:-sum(x['area']for x in k[1]))[:24]:pub.append({'material':mat,'planeOffsetMApprox':d,'faces':len(v),'areaM2':sum(x['area']for x in v),'minU':min(x['u0']for x in v),'maxU':max(x['u1']for x in v),'minY':min(x['y0']for x in v),'maxY':max(x['y1']for x in v)})
(R/'northern-striped-annex-mesh-audit-private.json').write_text(json.dumps(records));np.savez_compressed(R/'northern-striped-annex-mesh-private.npz',points=P,u=u,y=y,d=d if False else (P[:,[0,2]]-center)@N);print(pub,flush=True)
(R/'northern-striped-annex-mesh-audit-public.json').write_text(json.dumps({'limits':'Actual mesh face plane orientation/material diagnostic within source rectangular region, not automatic geometry change.','planeGroups':[{k:v for k,v in q.items()if k not in ('minU','maxU','minY','maxY')}for q in pub]},indent=2))
