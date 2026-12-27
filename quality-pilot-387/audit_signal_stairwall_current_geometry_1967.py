"""Ray audit selected physical scene against independently fitted stairwall
fixture plane. Identify actual modeled support surfaces, never float textures
over absent geometry without reporting discrepancy."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';q=json.load(open(O/'stairwall-rectified-fixtures-private.json'));f=json.load(open(O/'wall-detail-camera-frames-private.json'))
S=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
def uw(v):return np.array([v.x,v.z,-v.y])
rep=[]
for name,v in q.items():
 if not v['acceptedForTrial']:continue
 pts=np.array(v['worldCorners'])
 samples=[('center',pts.mean(0))]+[(str(i),p)for i,p in enumerate(pts)]
 for row in [65,67,68]:
  C=w(f[str(row)]['C']);hits=[]
  for j,p in samples:
   t=w(p);ray=(t-C).normalized();dst=(t-C).length
   hit,loc,normal,idx,obj,mat=S.ray_cast(deps,C,ray,distance=dst+3.)
   if hit:hits.append({'sample':j,'object':obj.name,'expectedDistance':dst,'actualDistance':(loc-C).length,'rayDifferenceM':(loc-C).length-dst,'hitWorld':uw(loc).tolist(),'normalWorld':uw(normal).tolist()})
   else:hits.append({'sample':j,'object':None})
  rep.append({'fixture':name,'trainingCamera':row,'hits':hits})
print([(v['fixture'],v['trainingCamera'],[(x['object'],round(x.get('rayDifferenceM',0),3))for x in v['hits'] if x['sample']=='center'])for v in rep])
(O/'stairwall-current-geometry-audit-public.json').write_text(json.dumps({'limits':'Actual selected scene raycast against frozen training-fit fixture corners. Near rails/people may occlude target. Ray difference is not true wall-normal offset if other geometry is first hit.','fixtures':rep},indent=2))
