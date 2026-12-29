"""Read-only evidence for old generic towers, tree assets and source facade
occlusion: exact source-camera rays across visible mismatch regions."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']()
cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))};q=cs[9];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);c=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[]
for row,pixels in ((9,((42,90),(160,80),(193,122),(295,80),(398,72),(452,105),(555,73),(40,165),(239,129),(340,144),(510,144),(669,120),(800,110))),(21,((540,215),(580,249),(640,260),(740,221),(765,256),(810,249),(570,179),(390,106))),(27,((115,240),(160,250),(230,220),(300,230)))):
 q=cs[row];c=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame'])
 for x,y in pixels:
  ray=B@A.T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];ray/=np.linalg.norm(ray);hit,l,n,ix,obj,m=s.ray_cast(deps,Vector(c),Vector(ray),distance=300)
  if not hit:continue
  r=dict(row=row,pixel=[x,y],object=obj.name,faceIndex=int(ix),location=list(l),matrix=list(m.translation),parent=obj.parent.name if obj.parent else None,instances=[])
  for it in deps.object_instances:
   if it.object.original==obj.original:
    diff=(it.matrix_world.translation-m.translation).length
    if diff<.5:r['instances'].append(dict(parent=it.parent.name if it.parent else None,object=it.object.name,translation=list(it.matrix_world.translation),distance=float(diff)))
  records.append(r);print(r,flush=True)
(R/'original-corridor-west-object-audit-private.json').write_text(json.dumps(records,indent=2))
