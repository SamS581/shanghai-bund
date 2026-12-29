"""Remove only the separately audited small generic obstacle within the
new source-supported adjacent promenade. Prior regional cleanup is fixed.
Original global mapped context remains unchanged."""
import bpy,bmesh,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 a=json.load(open(R/'original-corridor-next-proxy-audit-private.json'));o=bpy.data.objects[a['object']];m=o.data;assert len(m.vertices)==a['meshVertices'];n=len(m.vertices);parent=list(range(n))
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for e in m.edges:
  i,j=e.vertices;i=root(i);j=root(j)
  if i!=j:parent[j]=i
 groups={}
 for i in range(n):groups.setdefault(root(i),[]).append(i)
 chosen=[q for q in a['candidates']if q['qualifies'] and max(q['extent'][:2])<8 and .10<q['crossFraction']<.90 and len(q['observations'])>=3]
 assert len(chosen)==2 and sum(q['extent'][2]>.5 for q in chosen)==1
 remove=set()
 for q in chosen:
  ids=groups[q['root']];assert ids==q['vertices'];remove.update(ids)
 assert len(remove)==12
 o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i]for i in sorted(remove)],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update();bpy.context.view_layer.update()
 return dict(removedComponents=len(chosen),removedVertices=len(remove),remainingVertices=len(o.data.vertices),actualIntersections=sum(len(q['observations'])for q in chosen),failedWalkPrior=a['failedWalk'],limits='One scoped erroneous mapped box plus detached roof, within source-supported route and confirmed by actual forward ray. Source heldout scene shows open promenade. No global scene overwrite.')
