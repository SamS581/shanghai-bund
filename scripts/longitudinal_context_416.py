"""Trial fixed photographic longitudinal context only where it does not
duplicate an authored city shell. Meshes use existing geographic depth,
explicitly inferred in prior completion. No viewer-dependent switches."""
import bpy,json,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';objects=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('solid east context','solid building','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support'))]
V=[];F=[];offset=0
for o in objects:
 m=o.data;m.calc_loop_triangles();v=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',v);v=v.reshape(-1,3);M=np.asarray(o.matrix_world);v=v@M[:3,:3].T+M[:3,3];f=np.empty(len(m.loop_triangles)*3,'i4');m.loop_triangles.foreach_get('vertices',f);f=f.reshape(-1,3);V.extend(v.tolist());F.extend((f+offset).tolist());offset+=len(v)
bvh=BVHTree.FromPolygons(V,F,all_triangles=True);del V,F
report=[]
for name in ('north','south'):
 old=bpy.data.objects['fixed longitudinal city '+name];a=np.load(p/'longitudinal'/f'{name}-mesh.npz');X=a['positions'];P=np.stack([X[:,0],-X[:,2],X[:,1]],-1);F=a['triangles'];center=P[F].mean(1);keep=[]
 # Reject near-duplicate mapped surfaces and extreme long-edge depth tears.
 for i,c in enumerate(center):
  hit,normal,j,d=bvh.find_nearest(Vector(c),18.)
  if hit is None and c[2]>-6:keep.append(i)
 F=F[keep];L=np.max(np.linalg.norm(P[F]-P[np.roll(F,-1,axis=1)],axis=-1),axis=1);F=F[L<90];m=bpy.data.meshes.new('nonduplicated longitudinal '+name);m.from_pydata(P.tolist(),[],F.tolist());m.update();o=bpy.data.objects.new('clipped geographic longitudinal '+name,m);bpy.context.collection.objects.link(o);m.materials.append(old.data.materials[0]);u=m.uv_layers.new(name='UVMap');idx=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',idx);u.data.foreach_set('uv',a['uv'][idx].astype('f4').ravel());o.hide_render=True;report.append({'heading':name,'initialTriangles':len(a['triangles']),'retainedTriangles':len(F),'physicalExclusionRadiusM':18,'limits':'Prior fixed stereo and inferred depth context, dusk only; not a surveyed mesh.'})
(p/'longitudinal-context-416-report.json').write_text(json.dumps(report,indent=2))
