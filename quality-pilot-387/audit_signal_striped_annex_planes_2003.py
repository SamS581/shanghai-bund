"""Read-only actual model surface/material audit around newly triangulated
Signal Tower striped annex landmarks. Identify physical plane vs oversized
or blank atlas without moving geometry."""
import bpy,numpy as np,json,collections
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];M=json.loads((R/'northern-striped-annex-landmark-marks-private.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();W=lambda p:Vector((p[0],-p[2],p[1]));fit={}
for k in M['49']:
 if k in ('crop','scale'):continue
 H=np.zeros((3,3));b=np.zeros(3);obs=[]
 for i,r in M.items():
  i=int(i);uv=np.array(r[k])/float(r['scale'])+np.array(r['crop'][:2]);d=np.r_[(uv-K[:2,2])/K[0,0],1]@A;d/=np.linalg.norm(d);B=np.eye(3)-np.outer(d,d);H+=B;b+=B@C[i];obs.append((i,uv))
 p=np.linalg.solve(H,b);err=[];hits=[]
 for i,uv in obs:
  d=(p-C[i])@A.T;v=d[:2]/d[2]*K[0,0]+K[:2,2];err.append(float(np.linalg.norm(v-uv)));a=W(C[i]);z=W(p);hit,l,n,j,o,ma=s.ray_cast(deps,a,(z-a).normalized(),distance=(z-a).length+5)
  if hit:
   mat=''
   if o.type=='MESH' and 0<=j<len(o.data.polygons):
    mi=o.data.polygons[j].material_index
    if mi<len(o.data.materials)and o.data.materials[mi]:mat=o.data.materials[mi].name
   hits.append({'sourceRow':i,'object':o.name,'material':mat,'distanceBeforeMeasuredPointM':float((z-a).length-(l-a).length),'hitPoint':list(l)})
 fit[k]={'point':p.tolist(),'reprojectionErrorsPx':err,'sceneRayHits':hits}
# nearby scene mesh object names/materials; avoid dumping unrelated objects.
p=np.mean([v['point']for v in fit.values()],axis=0);center=np.array(W(p));meshes=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 if not any(k in o.name.lower()for k in ('signal','annex','stripe','tower','landmark')):continue
 bb=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);lo=bb.min(0);hi=bb.max(0);d=float(np.linalg.norm(np.maximum(np.maximum(lo-center,center-hi),0)))
 if d>16:continue
 meshes.append({'object':o.name,'vertices':len(o.data.vertices),'materials':[m.name for m in o.data.materials if m],'distanceM':d,'boundsMin':lo.tolist(),'boundsMax':hi.tolist()})
(R/'northern-striped-annex-plane-audit-private.json').write_text(json.dumps({'landmarks':fit,'nearbyMeshes':meshes},indent=2));pub={'limits':'Three calibrated training photos, approximate source feature marks, actual physical scene ray hits. No scene change.','landmarks':{k:{'medianTrainingErrorPx':float(np.median(v['reprojectionErrorsPx'])),'sceneHitMaterials':dict(collections.Counter(h['material']for h in v['sceneRayHits']))}for k,v in fit.items()},'nearbyMeshCount':len(meshes)}
(R/'northern-striped-annex-plane-audit-public.json').write_text(json.dumps(pub,indent=2));print(pub,flush=True);print([(m['object'],m['vertices'],m['materials'][:4])for m in meshes],flush=True)
