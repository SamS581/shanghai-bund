"""Conservative training-fit height correction for one isolated physical
mapped proxy volume. Preserve plan footprint, component topology and
materials. No target reserved imagery used by this builder."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'northern-proxy-roof-component-audit-private.json'));o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);inv=o.matrix_world.inverted();records=[]
 for d in D:
  if len(d['componentFaces'])>100 or len(d['componentVertices'])>200 or not d['roofVertices'] or d['trainingInliers']<4 or not all(v.startswith('1651 mapped facade proxy')for v in d['materials']):continue
  if abs(d['currentHeightM']-d['baseHeight'])>3 or d['currentHeightM']<10 or max(d['xyExtent'])>150 or abs(d['roofDeltaM'])>35:continue
  ids=np.asarray(d['componentVertices'],int);X=V[ids];lo=X[:,2].min();hi=X[:,2].max();assert abs(lo-d['baseZ'])<.01 and abs(hi-d['topZ'])<.01
  dz=float(d['roofDeltaM']);scale=(hi-lo+dz)/(hi-lo);assert .5<scale<1.6
  for i in ids:
   x=V[i].copy();x[2]=lo+(x[2]-lo)*scale;m.vertices[int(i)].co=inv@Vector(x)
  records.append(dict(face=d['face'],vertices=len(ids),oldHeightM=float(hi-lo),deltaM=dz,trainingInliers=d['trainingInliers'],medianHeightScatterM=d['medianHeightScatterM']))
 assert records,('no isolated eligible roof component')
 m.update();W=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);assert np.max(abs(W[:,:2]-V[:,:2]))<.001
 return dict(roofComponents=records,footprintUnchanged=True,limits='Source-supported height hypothesis on existing mapped visual proxy; not surveyed 3D scan.')
