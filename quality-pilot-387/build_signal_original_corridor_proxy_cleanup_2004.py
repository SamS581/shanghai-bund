"""Scoped reversible region-only cleanup. Remove disconnected inferred
mapped proxy components confirmed by actual west-camera rays and overlap
with the recovered source-supported physical pavement; preserve the rest of
the city mesh. Lift only the actual exposed old sunken visitor instance."""
import bpy,bmesh,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 a=json.load(open(R/'original-corridor-proxy-component-audit-private.json'));o=bpy.data.objects[a['object']];m=o.data;assert len(m.vertices)==a['meshVertices'];n=len(m.vertices);parent=list(range(n))
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for e in m.edges:
  i,j=e.vertices;i=root(i);j=root(j)
  if i!=j:parent[j]=i
 groups={}
 for i in range(n):groups.setdefault(root(i),[]).append(i)
 W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);chosen=[]
 for q in a['candidates']:
  # Actual reserve rays hit these low mapped proxy structures; no building
  # outside the original source promenade is removed.
  if not q['matchedActualRay'] or max(q['extent'][:2])>10 or not .1<q['crossFraction']<1.10 or q['lateralResidualM']>4 or q['topAboveDeckM']<1:continue
  ids=groups[q['root']];assert ids==q['vertices'];chosen.append(q)
 assert len(chosen)==2,[(q['root'],q['extent'])for q in chosen]
 remove=set()
 for q in chosen:
  remove.update(q['vertices']);c=np.asarray(q['center']);ext=np.asarray(q['extent'])
  # Separate cap faces share the exact same physical footprint. Remove
  # only matching disconnected coplanar caps, not neighboring buildings.
  for ids in groups.values():
   v=W[ids];center=(v.min(0)+v.max(0))/2;size=np.ptp(v,axis=0)
   if np.linalg.norm(center[:2]-c[:2])<.24 and np.max(abs(size[:2]-ext[:2]))<.30 and size[2]<.15 and abs(center[2]-(c[2]+ext[2]/2))<.2:remove.update(ids)
 o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i]for i in sorted(remove)],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update()
 # Actual pixel-ray instance parent is known; use exact ground mesh's
 # ray cast at XY, not nearest longitudinal row approximation.
 ray=json.load(open(R/'original-corridor-pixel-ghost-audit-private.json'));names={k['parent']for q in ray for k in q['instances']if k['parent'] and q['object'].startswith('HSRD scanned visitor')}
 assert len(names)==1;reanchored=[]
 ground=bpy.data.objects['2004 original corridor refined upper promenade paving']
 for name in names:
  ob=bpy.data.objects[name];p=ob.matrix_world.translation;local=ground.matrix_world.inverted()@(p+Vector((0,0,4)));hit,l,n,ix=ground.ray_cast(local,Vector((0,0,-1)),distance=10)
  assert hit;w=ground.matrix_world@l;dz=float(w.z-p.z);assert .8<dz<2.1
  ob.location.z+=dz;reanchored.append(dict(name=name,liftM=dz))
 bpy.context.view_layer.update()
 return dict(removedGenericComponents=len(chosen),removedVertices=len(remove),remainingProxyVertices=len(o.data.vertices),reanchored=reanchored,limits='Two actual source-promenade mapped proxy blocks plus footprint-matched detached roof caps, and one identified sunken visitor origin. Global original scene remains intact.')
