"""Export candidate physical pier surface quads for calibrated texture baking.
No photos or private poses in code; output local private."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith(('493 lamp anchored inferred pier','493 measured pier','493 stone cap','measured granite pier')):continue
 vv=np.array([list(o.matrix_world@v.co) for v in o.data.vertices]);v=vv[:,[0,2,1]];v[:,2]*=-1
 for q in o.data.polygons:
  ids=list(q.vertices)
  if len(ids)!=4 or q.area<.03:continue
  w=v[ids];n=np.cross(w[1]-w[0],w[2]-w[0]);n/=max(np.linalg.norm(n),1e-10)
  if abs(n[1])>.85 and n[1]<0:continue
  if n[1]<.6 and n[0]>.55:continue # river facing, not observed by promenade source
  rows.append(dict(object=o.name,face=q.index,world=w.tolist(),normal=n.tolist(),area=q.area,sourceStatus=str(o.get('sourceStatus','estimated style cap'))))
(p/'pier-surface-faces-543-private.json').write_text(json.dumps(rows));print('candidate faces',len(rows), 'total m2',sum(x['area'] for x in rows))
