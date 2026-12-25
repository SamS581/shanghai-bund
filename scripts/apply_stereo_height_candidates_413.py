"""Test conservative stereo-constrained height replacements on fixed mapped shells."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
data=json.load(open(p/'stereo-context-412/silhouette-report.json'))['selected']
out=[]
for b in data:
 o=bpy.data.objects.get('solid east context '+b['id'])
 if not o or not b['acceptedForRenderTrial']:continue
 m=o.data;v=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',v);v=v.reshape(-1,3);lo=float(v[:,2].min());h=float(v[:,2].max()-lo);new=b['estimatedNewHeightM'];assert h>1
 v[:,2]=lo+(v[:,2]-lo)*new/h;m.vertices.foreach_set('co',v.ravel())
 # UV facade cadence remains in physical stories; omit roof UV from scaling.
 u=m.uv_layers.get('UVMap')
 if u:
  for f in m.polygons:
   if abs(f.normal.z)<.5:
    for i in f.loop_indices:u.data[i].uv.y*=new/h
 m.update();o.data.materials[0]=bpy.data.materials['context glass curtainwall']
 out.append({'id':b['id'],'oldHeightM':h,'trialHeightM':new,'sourceBuildingMaskMedian':b['medianSourceBuildingMaskFraction']})
(p/'stereo-context-412/height-trial-report.json').write_text(json.dumps({'changes':out,'limits':'Candidate approximate height changes, map and silhouette validation; no exact building survey.'},indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-413-candidate.blend'))
