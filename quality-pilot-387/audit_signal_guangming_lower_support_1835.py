"""Inspect exact visible structural surfaces from the previous building reconstruction.
Only used face vertices, never generic full mesh vertex bounding box (orphan vertices possible).
"""
import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-guangming-support-audit-1835';O.mkdir(exist_ok=True);bpy.context.view_layer.update()
names=['1651 Bright source-consistent physical crown','1772 Guangming physical visible podium relief','1788 measured bevelled physical shaft','1791 connected crown and podium cap']
def pos(v):return [float(v[0]),float(v[2]),float(-v[1])]
report={}
for n in names:
 ob=bpy.data.objects[n];me=ob.data;rows=[];V=np.asarray([pos(ob.matrix_world@v.co)for v in me.vertices]);used=np.unique([i for p in me.polygons for i in p.vertices])
 for f in me.polygons:
  q=V[list(f.vertices)];center=q.mean(0)
  if n.startswith('1788') and (q[:,1].min()>26 or q[:,1].max()<24):continue
  if n.startswith('1772') and (q[:,1].min()>24.7 and q[:,1].max()<23.8):continue
  rows.append({'face':f.index,'material':me.materials[f.material_index].name if f.material_index<len(me.materials)else None,'xyz':q.tolist(),'center':center.tolist()})
 report[n]={'usedVertices':len(used),'boundsXYZ':[V[used].min(0).tolist(),V[used].max(0).tolist()],'faceCount':len(me.polygons),'selectedFaces':rows}
(O/'used-face-audit-private.json').write_text(json.dumps(report));print({k:(v['faceCount'],v['usedVertices'],v['boundsXYZ'])for k,v in report.items()})
