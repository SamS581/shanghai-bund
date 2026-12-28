"""Validate evaluated scan motion, exact fixed lower-body vertices, endpoint
loop continuity and local mesh/material counts; no motion-capture claim."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';d=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_scan_idle_motion_2004.py'))['build']();s=bpy.context.scene
def verts(obj):
 deps=bpy.context.evaluated_depsgraph_get();o=obj.evaluated_get(deps);m=o.to_mesh();a=np.array([tuple(o.matrix_world@v.co)for v in m.vertices]);o.to_mesh_clear();return a
s.frame_set(1);names=[x['name']for x in d['actors']];objs=[bpy.data.objects[n]for n in names];base=[verts(o)for o in objs];masks=[q[:,2]<q[:,2].min()+.40*(q[:,2].max()-q[:,2].min())for q in base];allstats={n:[]for n in names}
for frame in list(range(1,289,12))+[288]:
 s.frame_set(frame)
 for n,o,p,m in zip(names,objs,base,masks):
  q=verts(o);assert len(q)==len(p);delta=np.linalg.norm(q-p,axis=1);assert delta[m].max()<1.e-4,(n,frame,float(delta[m].max()))
  allstats[n].append(dict(frame=frame,maximumM=float(delta.max()),fixedLowerBodyMaxM=float(delta[m].max()),movingVertices=int((delta>.001).sum())))
for n in names:assert allstats[n][-1]['maximumM']<1e-4,(n,allstats[n][-1])
(R/'scan-idle-motion-audit-private.json').write_text(json.dumps(dict(actors=d['actors'],frames=allstats,fixedVertexToleranceM=.0001,limits=d['limits']),indent=2))
for n in names:print(n,'maxM',max(x['maximumM']for x in allstats[n]),'movingVertices',max(x['movingVertices']for x in allstats[n]),'fixedLower',max(x['fixedLowerBodyMaxM']for x in allstats[n]))
