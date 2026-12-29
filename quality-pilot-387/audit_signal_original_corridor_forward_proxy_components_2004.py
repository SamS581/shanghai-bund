"""Find disconnected proxy components producing known training-camera
contradictions. Source vegetation/sky labels are evidence, not automatic
deletion permission. Entire mapped city remains unmodified."""
import bpy,numpy as np,json,collections
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(R/'original-corridor-sixth-forward-visible-training-labels-private.json'));o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;n=len(m.vertices);parent=list(range(n))
def rt(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for e in m.edges:
 a,b=e.vertices;aa=rt(a);bb=rt(b)
 if aa!=bb:parent[bb]=aa
groups=collections.defaultdict(list)
for i in range(n):groups[rt(i)].append(i)
W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);hits=collections.defaultdict(list)
for q in D['rays']:
 if q.get('object')==o.name:
  ix=q['faceIndex'];assert 0<=ix<len(m.polygons);hits[rt(m.polygons[ix].vertices[0])].append(q)
data=[]
for k,rr in hits.items():
 ids=groups[k];v=W[ids];a=v.min(0);b=v.max(0);labs=collections.Counter(q['sourceTrainingLabel']for q in rr);r=dict(root=k,vertices=ids,center=((a+b)/2).tolist(),extent=(b-a).tolist(),trainingRows=sorted({q['row']for q in rr}),labelCounts=dict(labs),observations=len(rr),medianDistanceM=float(np.median([q['distanceM']for q in rr])));data.append(r);print({a:b for a,b in r.items()if a not in ('vertices','center')},flush=True)
(R/'original-corridor-sixth-forward-proxy-component-audit-private.json').write_text(json.dumps(dict(object=o.name,meshVertices=n,components=data),indent=2))

# Additional actual ray diagnostic: compare the selected city surface against
# independently triangulated training-only Pudong tracks. No scene changes.
from mathutils import Vector
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-pudong-train-cameras-private.json'))}
tracks=json.load(open(R/'original-corridor-sixth-pudong-tracks-private.json'));s=bpy.context.scene;dep=bpy.context.evaluated_depsgraph_get();rows=(150,156,162);tr=[]
for i,t in enumerate(tracks):
 for q in t['obs']:
  row=q['row']
  if row not in rows:continue
  p=Vector(B@np.asarray(C[row]['cameraLocalM']));target=Vector(t['world']);d=target-p;dist=d.length
  if dist<350:continue
  d.normalize();hit,l,n,ix,obj,M=s.ray_cast(dep,p,d,distance=3000);rec=dict(row=row,track=i,rangeMeasured=dist,hit=bool(hit))
  if hit:rec.update(object=obj.name,faceIndex=ix,distanceActual=(l-p).length,rangeDeltaM=(l-p).length-dist)
  tr.append(rec)
print('skyline rays',len(tr),'actual hit groups',collections.Counter(q.get('object')for q in tr).most_common(12),flush=True)
print('substantial foreground occluders',collections.Counter(q.get('object')for q in tr if q.get('rangeDeltaM',0)<-30).most_common(12),flush=True)
(R/'original-corridor-sixth-pudong-track-visible-depth-audit-private.json').write_text(json.dumps(tr,indent=2))
