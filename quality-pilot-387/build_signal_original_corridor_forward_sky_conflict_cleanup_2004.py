"""Conservative source-sky correction of one legacy photographic surface
plus a separately bounded mapped historic wall top, using only training
camera contradictions. Preserve current physical buildings and earlier
selected files. Independently validate the isolated candidate."""
import bpy,bmesh,numpy as np,json,collections,os
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-sixth-forward-sky-conflict-audit-private.json'));out={}
 # Legacy photographic triangle mesh is opaque, not the transparent masked
 # source ribbons. No blanket building visibility changes.
 q=next(v for v in D if v['object']=='2004 north independently supported photographic surfaces');o=bpy.data.objects[q['object']];m=o.data;assert len(m.vertices)==q['vertices'] and len(m.polygons)==q['faces']
 face=collections.defaultdict(list)
 for v in q['observations']:face[v['faceIndex']].append(v)
 chosen=[];totalSky=0
 for i,v in face.items():
  sky=[x for x in v if x['kind']=='sky'];b=[x for x in v if x['kind']=='building'];sv=len({x['row']for x in sky})
  if sv>=3 and not b:
   assert 0<=i<len(m.polygons);chosen.append(i);totalSky+=len(sky)
 assert 10<=len(chosen)<len(m.polygons)*.02
 if os.environ.get('BUND_EXPORT_SKY_GEOMETRY')=='1':
  worldFaces=[[list(o.matrix_world@m.vertices[k].co)for k in m.polygons[i].vertices]for i in chosen]
  (R/'original-corridor-forward-sky-conflict-geometry-private.json').write_text(json.dumps(dict(sourceObject=o.name,faces=worldFaces,selection='training-only multi-camera sky contradiction, no positive building rays'),separators=(',',':')))
 o.data=m.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in sorted(chosen)],context='FACES_ONLY');bm.to_mesh(o.data);bm.free();o.data.update()
 out['legacyPhotographicFaces']=dict(removed=len(chosen),original=q['faces'],skyTrainingRays=totalSky,minimumTrainingViews=3,buildingRaysOnRemovedFaces=0)
 # The small historic wall top has clearly disjoint positive building and
 # negative sky evidence. Clip only its vertical excess, preserve X/Y
 # coordinates and all lower faces. Historic facade itself kept.
 q=next(v for v in D if v['object']=='landmark 177931019 part 3');top=(q['skyZRange'][0]+q['buildingZRange'][1])*.5
 assert q['skyViews']>=3 and q['buildingViews']>=3 and q['skyZRange'][0]>q['buildingZRange'][1]+.5 and q['boundsMax'][2]-top>1.
 o=bpy.data.objects[q['object']];assert len(o.data.vertices)==q['vertices'] and len(o.data.polygons)==q['faces'];o.data=o.data.copy();inv=o.matrix_world.inverted();changed=0
 for v in o.data.vertices:
  p=o.matrix_world@v.co
  if p.z>top:p.z=top;v.co=inv@p;changed+=1
 assert changed>=2;o.data.update();out['wallTop']=dict(adjustedVertices=changed,heightReductionM=float(q['boundsMax'][2]-top),boundedRoofIntervalM=float(q['skyZRange'][0]-q['buildingZRange'][1]),trainingSkyRays=q['skyRays'],trainingBuildingRays=q['buildingRays'])
 bpy.context.view_layer.update()
 out['limits']='62 source-sky-dominant legacy photographic faces and bounded historic wall top only, no broad city deletion. Isolated candidate; actual independent appearance validation required.'
 return out
