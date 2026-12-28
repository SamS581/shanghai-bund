"""Read-only geometry/visibility inventory for central landward heritage gable.
Identify actual visible existing physical surfaces suitable for multi-view
photo material baking. Preserve model relief; do not overpaint occluding trees."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';o=bpy.data.objects['1679 source constrained adjoining gable wing'];m=o.data;V=np.array([tuple(o.matrix_world@v.co)for v in m.vertices]);F=[];rows=[];areas=collections.Counter();N= o.matrix_world.to_3x3().inverted().transposed();
for p in m.polygons:
 mat=m.materials[p.material_index]if p.material_index<len(m.materials)else None;n=N@p.normal;n.normalize();center=o.matrix_world@p.center;F.append({'indices':list(p.vertices),'faceIndex':p.index,'worldNormal':list(n),'worldCenter':list(center),'areaM2':p.area,'material':mat.name if mat else ''});areas[(mat.name if mat else '',tuple(np.round(n,1)))]+=p.area
print('area normals',[(k,float(v))for k,v in areas.most_common(20)],flush=True);(R/'landward-gable-facade-geometry-private.json').write_text(json.dumps({'vertices':V.tolist(),'faces':F},indent=2));
# Actual source camera ray audit; only projected source pixels where this
# exact object is first visible. Other structures and existing trees remain.
Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();toW=lambda p:Vector((p[0],-p[2],p[1]));counts=collections.Counter();R0=[]
for i in Q['training']:
 count=collections.Counter();cam=toW(C[i]);
 for y in range(25,490,7):
  for x in range(100,1050,7):
   d=np.r_[(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],1]@A;hit,l,n,ix,ob,ma=s.ray_cast(deps,cam,toW(d).normalized(),distance=700)
   if hit and ob.name==o.name and 0<=ix<len(m.polygons):count[ix]+=1;R0.append([int(i),x,y,ix,l.x,l.z,-l.y])
 counts.update(count);print('source',int(i),'visible',sum(count.values()),'faces',len(count),flush=True)
np.savez_compressed(R/'landward-gable-facade-visible-rays-private.npz',rays=np.asarray(R0,dtype=np.float32));pub={'trainingViews':len(Q['training']),'actualVisibleSourceRayCount':len(R0),'visibleFaces':len(counts),'meshFaces':len(m.polygons),'limits':'Actual first-visible existing geometry in training source cameras; source color masking still needed to remove real foliage or residual alignment mismatch.'};print(pub,flush=True);(R/'landward-gable-facade-visibility-public.json').write_text(json.dumps(pub,indent=2))
