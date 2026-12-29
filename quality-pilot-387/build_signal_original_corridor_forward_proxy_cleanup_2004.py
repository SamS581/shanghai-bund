"""Reversible isolated correction to explicitly reviewed disconnected
inferred city proxy components. Selection must be backed by multiple
training-camera sky contradictions and source-location evidence. No selected
base scene is saved or overwritten."""
import bpy,bmesh,json,numpy as np,collections
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-sixth-forward-proxy-component-audit-private.json'));S=json.load(open(R/'original-corridor-sixth-forward-proxy-selected-private.json'));o=bpy.data.objects[D['object']];m=o.data;assert len(m.vertices)==D['meshVertices'];n=len(m.vertices);parent=list(range(n))
 def rt(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 for e in m.edges:
  a,b=e.vertices;aa=rt(a);bb=rt(b)
  if aa!=bb:parent[bb]=aa
 groups=collections.defaultdict(list)
 for i in range(n):groups[rt(i)].append(i)
 W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);chosen=[q for q in D['components'] if q['root'] in S['roots']];assert len(chosen)==len(S['roots'])>=1
 remove=set();caps=[]
 for q in chosen:
  assert q['labelCounts'].get('10',0)>=3 and len(q['trainingRows'])>=2
  ids=groups[q['root']];assert ids==q['vertices'];remove.update(ids);c=np.asarray(q['center']);ext=np.asarray(q['extent'])
  # Only detached cap components matching the entire selected footprint.
  for k,ids in groups.items():
   if k==q['root']:continue
   v=W[ids];center=(v.min(0)+v.max(0))/2;size=np.ptp(v,axis=0)
   if np.linalg.norm(center[:2]-c[:2])<.24 and np.max(abs(size[:2]-ext[:2]))<.30 and size[2]<.15 and abs(center[2]-(c[2]+ext[2]/2))<.2:remove.update(ids);caps.append(k)
 assert len(remove)<n*.07
 o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i]for i in sorted(remove)],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update();bpy.context.view_layer.update()
 return dict(removedGenericComponents=len(chosen),matchedRoofCaps=len(set(caps)),removedVertices=len(remove),remainingProxyVertices=len(o.data.vertices),skyContradictionRays=sum(q['labelCounts'].get('10',0)for q in chosen),limits='Scoped removal only after training-view contradictions; source terrain/architecture/canopy remain intact. Actual withheld and walking clearance comparison still required.')
