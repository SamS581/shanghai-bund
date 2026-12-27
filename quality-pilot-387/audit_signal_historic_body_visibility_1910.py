"""Inspect actual first-visible geometry at training window and masonry targets, not holdouts."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-historic-body-render-1909';P=json.load(open(J/'signal-south-historic-body-atlas-1908/body-atlas-public.json'));centre=np.array(P['centreXZ']);n=np.array(P['facingXZ'])
cams={q['row']:q for q in json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'))['views']};scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();out=[]
marks={75:[[860,261],[890,242],[920,225],[949,215],[1005,249],[885,251],[906,245],[945,247]],77:[[890,248],[920,230],[950,216],[975,203],[1032,232],[930,242],[969,240]]}
for i,pts in marks.items():
 q=cams[i];assert q['role']=='training';C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
 for x,y in pts:
  d=f+(x-(q['W']-1)/2)*r/q['F']-(y-(q['H']-1)/2)*u/q['F'];d/=np.linalg.norm(d);ok,p,no,face,ob,mat=scene.ray_cast(dg,Vector((C[0],-C[2],C[1])),Vector((d[0],-d[2],d[1])),distance=400)
  if not ok:continue
  X=np.array([p.x,p.z,-p.y]);v=[]
  if ob.type=='MESH' and 0<=face<len(ob.data.polygons):
   for j in ob.data.polygons[face].vertices:
    pt=ob.matrix_world@ob.data.vertices[j].co;v.append([pt.x,pt.z,-pt.y])
  out.append({'row':i,'xy':[x,y],'object':ob.name,'face':face,'material':ob.data.polygons[face].material_index if ob.type=='MESH' and 0<=face<len(ob.data.polygons)else None,'hitXYZ':X.tolist(),'offsetFromNewPlaneM':float((X[[0,2]]-centre)@n),'vertices':v})
print(json.dumps(out,indent=2));(O/'body-visibility-public.json').write_text(json.dumps(out,indent=2))
