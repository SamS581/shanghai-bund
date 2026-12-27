"""Audit physical model intersections and existing lamp positions at the
three cross-view observed luminous points; no new geometry."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
x=json.load(open(O/'road-warm-light-fit-private.json'));s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(a):return Vector((a[0],-a[2],a[1]))
results={}
for k,v in x.items():
 p=w(v['position']);start=p+Vector((0,0,1));down=Vector((0,0,-1));hits=[]
 for _ in range(35):
  h,l,n,i,o,m=s.ray_cast(deps,start,down,distance=18)
  if not h:break
  if n.z>.55:hits.append({'object':o.name,'groundBelowHeadM':float(p.z-l.z),'normalZ':float(n.z)})
  start=l+down*.02
 nearby=[]
 for o in s.objects:
  if o.type=='LIGHT':
   d=(o.matrix_world.translation-p).length
   if d<10:nearby.append({'name':o.name,'type':'LIGHT','distanceM':d,'energyW':o.data.energy})
  elif o.type=='MESH' and any(v in o.name.lower()for v in ['lamp','lantern','streetlight','light post','lighting pole','street light']):
   # Individual nearest vertex distance, not giant merged-object bbox.
   a=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);M=np.array(o.matrix_world);a=a@M[:3,:3].T+M[:3,3]
   d=np.linalg.norm(a-np.array(p),axis=1)
   if len(d) and d.min()<3:nearby.append({'name':o.name,'type':'MESH','distanceM':float(d.min())})
 print(k,'intersections',hits,'existing',nearby,flush=True)
 results[k]={'hits':hits,'nearby':nearby}
(O/'road-warm-light-scene-audit-public.json').write_text(json.dumps({'limits':'Existing physical scene ray/nearest mesh audit at training-source luminous points. Pole anchoring and light intensity not independently recovered.','groups':results},indent=2))
