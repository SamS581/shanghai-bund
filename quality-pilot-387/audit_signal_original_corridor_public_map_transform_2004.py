"""Verify recovered earlier public OSM map coordinates against current exact
native scene positions before extending mapped land. No scene changes/render."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';O=Path.cwd()/'restore/map-reference/verified-old';D=json.load(open(O/'buildings-433.json'))['buildings'];bank=np.asarray(json.load(open(O/'banks.json'))['rows']);out=[]
def world(o):
 v=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',v);M=np.asarray(o.matrix_world);return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
for b in D:
 o=bpy.data.objects.get('solid east context '+b['id'])
 if not o or o.type!='MESH' or o.hide_render:continue
 p=world(o);r=np.asarray(b['ring']);xy=r*np.array([1,-1]);M=np.min(np.linalg.norm(xy[:,None,:]-p[None,:,:2],axis=-1),axis=1)
 out.append(dict(id=b['id'],sourceRingVertices=len(r),nativeVertices=len(p),maxHorizontalVertexResidualM=float(M.max()),medianHorizontalVertexResidualM=float(np.median(M)),nativeBottomM=float(p[:,2].min()),nativeTopM=float(p[:,2].max()),sourceBuildingHeightM=float(b['height'])))
# Exact known map river landmarks, compare existing native mapped shoreline
# vertices against prior 3m samples of east/west shore. No arbitrary transform.
shore={}
for name in ('actual far east retaining shoreline','1691 inferred bank wall below prior water elevation','1691 separate physical trial water datum','2004 public-map north scenic water'):
 o=bpy.data.objects.get(name)
 if not o or o.type!='MESH' or o.hide_render:continue
 p=world(o);q=p[(p[:,1]>=-bank[-1,0])&(p[:,1]<=-bank[0,0])]
 if not len(q):continue
 e=np.interp(-q[:,1],bank[:,0],bank[:,2]);w=np.interp(-q[:,1],bank[:,0],bank[:,1]);a=np.minimum(abs(q[:,0]-e),abs(q[:,0]-w));shore[name]=dict(nativeVertices=len(p),inPriorRange=len(q),nearShoreWithin1M=int((a<1).sum()),horizontalResidualPercentilesM=np.quantile(a,[.1,.25,.5,.75,.9]).tolist(),nativeZRangeM=[float(p[:,2].min()),float(p[:,2].max())])
good=[v for v in out if v['maxHorizontalVertexResidualM']<.10]
rec=dict(priorPublicMapFootprints=len(D),nativeSameIdFootprints=len(out),nativeExactCoordinateMatches=len(good),sameIdFootprints=out,shoreline=shore,verifiedPublicOriginTransform=len(good)>=5,limits='Exact earlier OSM public source coordinates and native identical object IDs; origin comes from public repo. Horizontal transform only; source ground/elevation not validated here.')
(R/'original-corridor-public-map-transform-native-audit-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items()if k!='sameIdFootprints'},flush=True)
