"""Resolve actual render-visible geometry at manually cross-time-triangulated landmark directions.
No render changes; compare scene mesh visibility, names and locations, not certified survey.
"""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-calibrated-1934';R=json.load(open(O/'night-manual-upperpath-public.json'));S=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();P=next(x for x in R['poses']if x['role']=='reserve appearance')['cameraCentreXYZ']
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return [float(v.x),float(v.z),float(-v.y)]
rep={'limits':'Actual scene ray audit using approximate hand-triangulated architectural landmark directions. Full photo remains unqualified exact pose; names and coordinates are diagnostic.','landmarks':[],'namedObjects':[]}
for name,q in R['landmarkTriangulation'].items():
 T=w(q['XYZ']);origin=w(P);d=(T-origin).normalized();hits=[]
 for k in range(10):
  ok,p,no,face,obj,mat=S.ray_cast(dg,origin,d,distance=5000)
  if not ok:break
  hits.append({'object':obj.name,'renderHidden':obj.hide_render,'XYZ':xyz(p),'distanceFromLandmarkM':float((p-T).length),'material':obj.data.materials[obj.data.polygons[face].material_index].name if obj.type=='MESH'and 0<=face<len(obj.data.polygons)and len(obj.data.materials)>obj.data.polygons[face].material_index and obj.data.materials[obj.data.polygons[face].material_index]else None})
  if not obj.hide_render:break
  origin=p+d*.02
 rep['landmarks'].append({'landmark':name,'approxXYZ':q['XYZ'],'hits':hits})
for o in S.objects:
 if not any(k in o.name.lower()for k in ['hsbc','custom','magnolia','union','waldorf','clock tower','clocktower','dome']):continue
 if o.type!='MESH':continue
 v=np.asarray([xyz(o.matrix_world@Vector(b))for b in o.bound_box])
 if any(k in o.name.lower()for k in ['hsbc','custom','magnolia','union','waldorf','clock']):rep['namedObjects'].append({'name':o.name,'hidden':o.hide_render,'minXYZ':v.min(0).tolist(),'maxXYZ':v.max(0).tolist(),'faces':len(o.data.polygons)})
(O/'night-landmark-visibility-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
