"""Audit already selected physical Pearl Tower silhouette. Return only
model-space shapes/visible vertices, not personal source-camera information."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958';rows=[];parts=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render:continue
 bounds=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);p=bounds[:,[0,2,1]];p[:,2]*=-1;lo=p.min(0);hi=p.max(0)
 if hi[1]<50 or lo[0]>1035 or hi[0]<740 or lo[2]>-120 or hi[2]<-370:continue
 if len(o.data.vertices)>500000:continue
 verts=np.array([o.matrix_world@v.co for v in o.data.vertices]);P=verts[:,[0,2,1]];P[:,2]*=-1;m=(np.linalg.norm(P[:,[0,2]]-[880,-248],axis=1)<105)&(P[:,1]>35);v=P[m]
 if len(v)<5:continue
 rows.append({'object':o.name,'points':len(v),'boundsMap':[v.min(0).tolist(),v.max(0).tolist()],'materialNames':[i.name if i else None for i in o.data.materials]});parts.append(v);print(rows[-1],flush=True)
np.savez_compressed(O/'east-external-pearl-selected-geometry-private.npz',points=np.concatenate(parts))
(O/'east-external-pearl-selected-geometry-public.json').write_text(json.dumps({'objects':rows,'limits':'Existing selected model geometry near Pearl tower; no new fit. Filtered world coordinates only. Actual source pose audit separate.'},indent=2))
