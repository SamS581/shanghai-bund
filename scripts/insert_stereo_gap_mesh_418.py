"""Clip actual fixed surface patches against authored mapped city mesh.
Geometry remains measured, no view-dependent source switching.
Only dusk photographic radiance is observed in these source views."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path.cwd()/'quality-pilot-387';src=p/'stereo-gap-mesh-418';d=json.load(open(src/'report.json'))
objects=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('solid east context','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support'))]
V=[];F=[];off=0
for o in objects:
 m=o.data;m.calc_loop_triangles();v=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',v);v=v.reshape(-1,3);M=np.asarray(o.matrix_world);v=v@M[:3,:3].T+M[:3,3];t=np.empty(len(m.loop_triangles)*3,'i4');m.loop_triangles.foreach_get('vertices',t);t=t.reshape(-1,3);V.extend(v.tolist());F.extend((t+off).tolist());off+=len(v)
bvh=BVHTree.FromPolygons(V,F,all_triangles=True);del V,F
result=[]
for r in d['sources']:
 i=r['sourceId'];q=np.load(src/(i+'-mesh.npz'));X=q['positions'];P=np.stack([X[:,0],-X[:,2],X[:,1]],-1);F=q['triangles'];center=P[F].mean(1);keep=[]
 for j,c in enumerate(center):
  hit,normal,idx,dist=bvh.find_nearest(Vector(c),16)
  if hit is None:keep.append(j)
 if len(keep)<10:continue
 F=F[keep];m=bpy.data.meshes.new('measured gap surface '+i);m.from_pydata(P.tolist(),[],F.tolist());m.update();o=bpy.data.objects.new('measured gap surface '+i,m);bpy.context.collection.objects.link(o);o.hide_render=True
 mat=bpy.data.materials.new('native actual gap radiance '+i);mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;n.clear();tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(src/(i+'-texture.jpg')),check_existing=True);tex.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='UVMap';l.new(uv.outputs[0],tex.inputs[0]);em=n.new('ShaderNodeEmission');em.inputs[1].default_value=1.;l.new(tex.outputs['Color'],em.inputs[0]);out=n.new('ShaderNodeOutputMaterial');l.new(em.outputs[0],out.inputs['Surface']);m.materials.append(mat);u=m.uv_layers.new(name='UVMap');idx=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',idx);u.data.foreach_set('uv',q['uv'][idx].astype('f4').ravel())
 result.append({'sourceId':i,'retainedTriangles':len(F),'originalTriangles':r['triangles']})
rep={'source':'andreymaznyak / Mapillary CC BY-SA4.0','physicalShellExclusionM':16,'sourceMeshes':len(result),'retainedTriangles':sum(r['retainedTriangles'] for r in result),'results':result,'limits':'Dusk captured front surfaces only; no back completion; clipped within 16m of modeled physical mesh families; remaining overlap and stereo tearing must be visually tested.'};(p/'stereo-gap-mesh-418/clip-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
