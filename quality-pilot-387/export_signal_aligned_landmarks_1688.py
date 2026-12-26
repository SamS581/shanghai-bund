"""Export existing physical landmark geometry and nearest architectural
occluders into each calibrated view. Preserve distinct model geometry
labels and vertices for selective alignment and source projection.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-aligned-landmarks-1688';O.mkdir(exist_ok=True)
s=bpy.context.scene;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def B(v):return np.array([v[0],-v[2],v[1]])
basis=np.stack([B(r),B(u),B(f)],axis=1);rows=[];tri=[];tags=[];names=[];verts={}
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render:continue
 n=ob.name
 landmark=0 if n.startswith('873 ') else 1 if n.startswith('921 Union') else 2 if n.startswith('1688 Gaodeng') else -1
 # All original near architectural occluders from source-gated physical scene.
 # Only target landmark mesh surfaces receive new materials.
 occluder=n.startswith(('1665 physical coherent near-context facade','1679 source constrained adjoining gable','solid west context','1651','921 Waldorf')) and 'land' not in n.lower()
 if landmark<0 and not occluder:continue
 me=ob.data;me.calc_loop_triangles();vv=np.array([tuple(ob.matrix_world@v.co)for v in me.vertices],dtype=np.float32);ff=np.array([tuple(q.vertices)for q in me.loop_triangles],dtype=np.int32)
 if not len(ff):continue
 tri.append(vv[ff]);tags.append(np.full(len(ff),landmark,np.int8));names.append({'object':n,'landmark':landmark,'triangles':len(ff)})
 if landmark>=0:
  k=str(landmark)
  if k not in verts:verts[k]=[]
  if 'solid core' in n or 'smoked glass' in n or 'warm grey stone' in n:verts[k].append(vv)
T=np.concatenate(tri);L=np.concatenate(tags)
print('triangles',len(T),'landmarks',[(i,int((L==i).sum()))for i in range(3)])
np.savez_compressed(O/'landmark-triangles-private.npz',triangles=T,labels=L,**{f'vertices{k}':np.concatenate(v)for k,v in verts.items()if v})
for i in (63,65,67,69):
 t=(T-B(C[i]))@basis;t.astype('<f4').tofile(O/f'source{i}-landmark-triangles-private.f32')
 rows.append({'camera':i,'cameraWorldBlender':B(C[i]).tolist(),'cameraBasisBlender':basis.tolist(),'maxDepthM':1024,'triangles':len(T)})
(O/'landmark-export-public.json').write_text(json.dumps({'views':rows,'objects':names,'limits':'Existing physical geometries only, nearby architectural occlusion surfaces included. No background plate, new fitting/texture test pending.'},indent=2))
