"""Transfer only exactly matching source-validated sky-conflict triangles
to alternate physical lighting geometry. If meshes differ, retain unmatched
faces. Historic wall trim requires exact original bounds and topology."""
import bpy,bmesh,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode):
 assert mode in ('day','night')
 D=json.load(open(R/'original-corridor-forward-sky-conflict-geometry-private.json'));Q=json.load(open(R/'original-corridor-sixth-forward-sky-conflict-audit-private.json'))
 def key(v):return tuple(sorted(tuple(row)for row in np.rint(np.asarray(v)*1000).astype(np.int64)))
 K={key(q)for q in D['faces']};assert len(K)>=10
 matches=[]
 for o in bpy.data.objects:
  if o.type!='MESH' or not o.name.startswith('2004 north independently supported photographic surfaces'):continue
  if o.hide_render:continue
  m=o.data;W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);chosen=[p.index for p in m.polygons if key(W[list(p.vertices)]) in K]
  if not chosen:continue
  assert len(chosen)<.02*len(m.polygons);o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in chosen],context='FACES_ONLY');bm.to_mesh(o.data);bm.free();o.data.update();matches.append(dict(object=o.name,exactMatchedFaces=len(chosen)))
 w=next(v for v in Q if v['object']=='landmark 177931019 part 3');top=(w['skyZRange'][0]+w['buildingZRange'][1])*.5;o=bpy.data.objects.get(w['object']);changed=0
 if o and o.type=='MESH' and len(o.data.vertices)==w['vertices'] and len(o.data.polygons)==w['faces']:
  xyz=np.asarray([list(o.matrix_world@v.co)for v in o.data.vertices])
  if np.max(abs(xyz.min(0)-w['boundsMin']))<.005 and np.max(abs(xyz.max(0)-w['boundsMax']))<.005:
   o.data=o.data.copy();inv=o.matrix_world.inverted()
   for v in o.data.vertices:
    p=o.matrix_world@v.co
    if p.z>top:p.z=top;v.co=inv@p;changed+=1
   o.data.update()
 bpy.context.view_layer.update()
 return dict(mode=mode,sourceCandidateFaces=len(K),matches=matches,exactMatchedWallTopVertices=changed,limits='Only source-validated exactly coincident mesh triangles and matching wall geometry transferred to this lighting mode. No inferred deletion of unmatched geometry; actual alternate-mode view required.')
