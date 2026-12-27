"""Replace generic T-like roof shapes with source-constrained decorative line silhouettes.
Only visible artistic geometry; no mechanical/functional crane reconstruction."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
def apply(scene,O):
 G=json.load(open(O/'construction-tower-volume-public.json'));P=json.load(open(O/'construction-roof-silhouettes-public.json'))['visualPoints'];P={k:np.array(v) for k,v in P.items()};S=np.array(G['sideXYZ']);N=np.array(G['inwardXYZ'])
 old=[o for o in scene.objects if o.name.startswith('1952 inferred roof silhouette')];assert len(old)>0
 mat=bpy.data.materials['1952 visual nonfunctional crane steel']
 for o in old:bpy.data.objects.remove(o,do_unlink=True)
 def w(v):return Vector((v[0],-v[2],v[1]))
 out=[]
 def beam(a,b,rad,label):
  A=w(a);B=w(b);v=B-A
  if v.length<1e-3:return
  bpy.ops.mesh.primitive_cylinder_add(vertices=8,radius=rad,depth=v.length,location=(A+B)/2);o=bpy.context.object;o.name='1953 source-bounded visual roof '+label;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(mat);out.append(o)
  return o
 R=P['rightRoot'];T=P['rightTop'];C=P['rightJibPivot'];D=P['rightJibTip'];L=P['leftRoot'];M=P['leftTop']
 beam(R,T,.72,'tall upright');beam(C,D,.55,'slant far jib');beam(C-[0,2.3,0],D-[0,2.3,0],.32,'slant lower chord')
 for a in [.17,.34,.51,.68,.85]:
  q=C+(D-C)*a;beam(q,q-[0,2.3,0],.17,'decorative brace')
 beam(C,C+S*9+[0,2,0],.43,'short reverse silhouette')
 beam(L,M,.63,'low upright')
 # Second smaller diagonal suggested by training silhouette; approximate.
 tip=M-S*30+np.array([0,16,0]);beam(M,tip,.41,'smaller angled silhouette');beam(tip,tip-[0,9,0],.1,'thin hanging line')
 bpy.context.view_layer.update()
 return {'removedGenericObjects':len(old),'newVisualObjects':len(out),'names':[o.name for o in out],'limits':'Six training views constrain visible decorative silhouette. Unseen details inferred, no functional construction.'}
