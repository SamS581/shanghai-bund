"""Locate current mapped tower near the six-view triangulated roof. Read-only
world bounds + ray audit; don't add a duplicate existing building."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];F=json.loads((R/'missing-landward-tower-fit-private.json').read_text());S=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();center=np.mean([F[k]['point']for k in ('roofLeft','roofRight','logoCenter','shoulderLeft','shoulderRight')],axis=0);w=lambda p:Vector((p[0],-p[2],p[1]));target=w(center);near=[];rays=[]
for ob in S.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 b=np.array([tuple(ob.matrix_world@Vector(v))for v in ob.bound_box]);mn,mx=b.min(0),b.max(0);distance=float(np.linalg.norm(np.maximum(mn[:2]-np.array(target[:2]),np.maximum(np.array(target[:2])-mx[:2],0))));sz=mx-mn
 if distance<=28 and sz[2]>=8 and sz[0]<400 and sz[1]<400:near.append({'name':ob.name,'distanceToRoofXYM':distance,'sizeXYZ':sz.tolist(),'topWorldZ':float(mx[2]),'mergeCandidate':abs(mx[2]-target.z)<45})
near.sort(key=lambda x:x['distanceToRoofXYM']);
for i in (49,54,56,57):
 c=w(C[i]);r=target-c;hit,l,n,ix,ob,ma=S.ray_cast(deps,c,r.normalized(),distance=r.length+30);rays.append({'sourceIndex':i,'targetDistanceM':r.length,'currentVisibleObject':ob.name if hit else None,'actualHitDistanceM':float((l-c).length)if hit else None})
print('near',near[:25],'rays',rays,flush=True);(R/'missing-landward-tower-current-scene-audit-private.json').write_text(json.dumps({'nearby':near,'rayHits':rays},indent=2))
