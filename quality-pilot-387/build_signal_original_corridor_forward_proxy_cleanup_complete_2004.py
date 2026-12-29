"""Remove the training-contradicted generic proxy body and its reviewed
detached exact-height cap triangles within the same footprint. Previous
global selected blend unchanged; use isolated candidate only."""
import bpy,bmesh,numpy as np,json,runpy,collections
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967'
def build():
 first=runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_2004.py'))['build']()
 D=json.load(open(R/'original-corridor-sixth-forward-roof-footprint-private.json'));o=bpy.data.objects[D['object']];m=o.data;n=len(m.vertices);assert n==D['meshVertices']
 parent=list(range(n))
 def rt(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 for e in m.edges:
  a,b=e.vertices;aa=rt(a);bb=rt(b)
  if aa!=bb:parent[bb]=aa
 groups=collections.defaultdict(list)
 for i in range(n):groups[rt(i)].append(i)
 chosen=D['components'];assert len(chosen)>=2 and sum(v['trainingSkyRays']for v in chosen)>=10
 remove=set()
 for q in chosen:
  ids=groups[q['root']];assert ids==q['vertices'] and q['sharedBodyTopVertices']>=2 and q['extent'][2]<.016;remove.update(ids)
 assert len(remove)<100
 o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i]for i in sorted(remove)],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update();bpy.context.view_layer.update()
 return dict(priorBody=first,removedDetachedCapComponents=len(chosen),removedCapVertices=len(remove),trainingSkyContradictionRays=sum(v['trainingSkyRays']for v in chosen),remainingProxyVertices=len(o.data.vertices),limits='Confirmed body and detached matching roof footprint only; selected source blend and true historic architecture unchanged. New actual independent render and route tests required.')
