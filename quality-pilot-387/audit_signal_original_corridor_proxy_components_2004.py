"""Read-only mesh component audit for mapped generic city proxies occupying
source-surveyed upper promenade. Only small disconnected components within
the actual source-backed physical corridor become targeted candidates."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(R/'original-corridor-refined-deck-private.json'));H=json.load(open(R/'original-corridor-hedge-fit-private.json'));A=np.asarray(D['vertices']).reshape(-1,31,3);front=np.asarray(H['front']);shore=A[:,0,:];center=A[:,15,:];ss=np.asarray(H['stations']);o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;n=len(m.vertices);parent=list(range(n))
def root(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for e in m.edges:
 a,b=e.vertices;aa=root(a);bb=root(b)
 if aa!=bb:parent[bb]=aa
groups={}
for i in range(n):groups.setdefault(root(i),[]).append(i)
W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);rec=[];ray=json.load(open(R/'original-corridor-west-object-audit-private.json')) if (R/'original-corridor-west-object-audit-private.json').exists() else []
hitRoots=set()
for q in ray:
 if q['object']==o.name and 0<=q.get('faceIndex',-1)<len(m.polygons):
  hitRoots.add(root(int(m.polygons[q['faceIndex']].vertices[0])))
for ids in groups.values():
 v=W[ids];a=v.min(0);b=v.max(0);c=(a+b)/2;i=int(np.argmin(np.linalg.norm(center[:,:2]-c[:2],axis=1)));line=front[i]-shore[i];t=float((c[:2]-shore[i,:2])@line[:2]/max(.001,line[:2]@line[:2]));near=np.linalg.norm(c[:2]-(shore[i,:2]+t*line[:2]));z=shore[i,2]+t*line[2];extent=b-a;r=root(ids[0]);hit=r in hitRoots
 if hit or (.02<t<.98 and near<2.0 and b[2]>z+.4 and max(extent[:2])<18 and ss[0]+1<ss[i]<ss[-1]-1):
  rec.append(dict(root=r,vertices=ids,center=c.tolist(),extent=extent.tolist(),alongStation=float(ss[i]),crossFraction=t,lateralResidualM=float(near),topAboveDeckM=float(b[2]-z),matchedActualRay=hit,qualifies=bool(.02<t<.98 and near<2.0 and b[2]>z+.4 and max(extent[:2])<18 and ss[0]+1<ss[i]<ss[-1]-1)))
for q in rec:print({k:v for k,v in q.items()if k!='vertices'},'vertex count',len(q['vertices']),flush=True)
(R/'original-corridor-proxy-component-audit-private.json').write_text(json.dumps(dict(object=o.name,meshVertices=n,components=len(groups),candidates=rec,limits='Only source corridor occupancy and actual ray intersection evidence; no mutation at audit stage.'),indent=2));print('total components',len(groups),'candidate count',len(rec),flush=True)
