"""Read-only actual active 3D scene audit before a directory fixture trial.
Find existing wayfinding/fixture geometry within 1.25m of independently
qualified panel plane. No geometry added and no scene saved. Existing
unrelated foliage/bench not treated as directory duplicates.
"""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/wayfinding-1425/planes-1429';Q=json.load(open(p/'wayfinding-planes-1429-private.json'));selected=[q for q in Q if q['qualifiedTopPlane']];assert selected
bpy.app.driver_namespace['apply_selected_923']('dusk');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();rows=[]
for q in selected:
 P=np.asarray(q['cornersWorldM']);C=P.mean(0);near=[]
 for it in dg.object_instances:
  ob=it.object
  if ob.type!='MESH' or ob.hide_render or (it.parent and it.parent.hide_render):continue
  name=ob.name;mm=[m.name for m in ob.data.materials if m];A=np.asarray(it.matrix_world);bb=np.asarray([list(v) for v in ob.bound_box])@A[:3,:3].T+A[:3,3];bb=bb[:,[0,2,1]]*[1,1,-1];lo=bb.min(0);hi=bb.max(0);dist=np.linalg.norm(np.maximum(np.maximum(lo-C,C-hi),0))
  if dist>1.25:continue
  # Huge context meshes frequently enclose the same world point; qualify
  # local fixture-shaped bbox and explicitly list any near directory name.
  small=np.ptp(bb,axis=0);kw=('sign','directory','wayfinding','kiosk','fixture','lamp','notice','post','pillar','information')
  if max(small)>14 and not any(k in name.lower() for k in ('sign','directory','wayfinding')):continue
  if max(small)>14:continue
  near.append({'name':name,'materialNames':mm,'boundsWorldM':[lo.tolist(),hi.tolist()],'bboxGapM':float(dist),'localHeightM':float(small[1]),'localXZExtentM':[float(small[0]),float(small[2])],'possibleDirectoryDuplicate':bool(any(k in name.lower() for k in ('sign','directory','wayfinding','information')) and small[1]>1.)})
 rows.append({'candidateAxis':q['candidateAxis'],'nearbyLocalMeshes':near,'possibleDirectoryDuplicates':sum(q['possibleDirectoryDuplicate'] for q in near)})
(p/'active-wayfinding-1427-private.json').write_text(json.dumps(rows,indent=2));(p/'active-wayfinding-1427-public.json').write_text(json.dumps({'rows':[{'candidateAxis':q['candidateAxis'],'nearbyLocalMeshes':len(q['nearbyLocalMeshes']),'possibleDirectoryDuplicates':q['possibleDirectoryDuplicates']}for q in rows],'limits':'Read-only active evaluated mesh bounding boxes, names and materials. Not collision certified; inspect actual nearby meshes before creating panel.'},indent=2));print('1427 active directory scene audit',[(q['candidateAxis'],len(q['nearbyLocalMeshes']),q['possibleDirectoryDuplicates']) for q in rows],flush=True)
