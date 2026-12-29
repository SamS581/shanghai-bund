"""Actual ray intersection audit for conspicuous existing generic scene
fragments in regional source camera. Read-only; no objects changed."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));M['build']()
cs={q['row']:q for q in json.load(open(R/'original-corridor-reference-cameras-private.json'))};q=cs[9];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);c=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[]
# Pixel locations identified in actual rendered regional proof; diagnostic only.
for x,y in ((380,330),(376,334),(382,336),(79,195),(120,193),(213,177),(329,207)):
 ray=B@A.T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];ray/=np.linalg.norm(ray);hit,l,n,ix,obj,m=s.ray_cast(deps,Vector(c),Vector(ray),distance=300)
 if not hit:continue
 r=dict(pixel=[x,y],object=obj.name,location=list(l),matrix=list(m.translation),parent=obj.parent.name if obj.parent else None,instances=[])
 for it in deps.object_instances:
  if it.object.original==obj.original:
   diff=(it.matrix_world.translation-m.translation).length
   if diff<.5:r['instances'].append(dict(parent=it.parent.name if it.parent else None,object=it.object.name,translation=list(it.matrix_world.translation),distance=float(diff)))
 records.append(r);print(r,flush=True)
(R/'original-corridor-pixel-ghost-audit-private.json').write_text(json.dumps(records,indent=2))
