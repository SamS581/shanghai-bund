"""Training-only first-region Pudong track visibility audit, no changes to
geometry. Compare known measured feature depth and existing ray-hit depth to
identify potential wrongly placed foreground projections; positive matches
prevent indiscriminate removal. Transparent render material flagged.
"""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def audit():
 C={q['row']:q for q in json.load(open(R/'original-corridor-first-pudong-train-cameras-private.json'))};D=json.load(open(R/'original-corridor-first-pudong-tracks-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();records=[]
 for i,t in enumerate(D):
  for q in t['obs']:
   row=q['row']
   if row not in (6,12,18,24,30):continue
   p=Vector(B@np.asarray(C[row]['cameraLocalM']));target=Vector(t['world']);d=target-p;dist=d.length
   if dist<200:continue
   hit,l,n,ix,o,M=s.ray_cast(dep,p,d.normalized(),distance=3000);rec=dict(row=row,track=i,measuredRangeM=dist,hit=bool(hit))
   if hit:
    ev=o.evaluated_get(dep);m=ev.data.materials[ev.data.polygons[ix].material_index] if ev.type=='MESH' and ix<len(ev.data.polygons)and len(ev.data.materials) else None;transparent=bool(m and m.use_nodes and any(n.type=='BSDF_TRANSPARENT'for n in m.node_tree.nodes));rec.update(object=o.name,faceIndex=ix,rangeDeltaM=(l-p).length-dist,transparentMaterial=transparent)
   records.append(rec)
 G=collections.defaultdict(list)
 for q in records:
  if q['hit']:G[q['object']].append(q)
 summary=[]
 for k,v in sorted(G.items(),key=lambda z:-len(z[1])):
  a=np.array([q['rangeDeltaM']for q in v]);summary.append(dict(object=k,rays=len(v),distinctTrainingViews=len({q['row']for q in v}),medianDeltaM=float(np.median(a)),closerBy30M=int((a<-30).sum()),within10M=int((abs(a)<10).sum()),transparentHits=sum(q['transparentMaterial']for q in v)))
 (R/'original-corridor-first-pudong-track-depth-audit-private.json').write_text(json.dumps(dict(records=records,summary=summary,limits='Training-only ray depth disagreement diagnosis; no geometry changed. Do not select removals without separate independent render evaluation.'),indent=2));print('first-region depth audit',summary[:12],flush=True);return summary
