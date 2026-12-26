"""Audit actual post-glass line-of-sight across the 118F render; classify
first opaque object and its world-space position. This is a candidate
diagnostic, not a render or reconstruction selection."""
import json,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_shanghai_single_skin_1609.py').read_text()
src=src.split('keys=sys.argv')[0].replace("O=D/'actual-1609'","O=D/'actual-1611-audit'")
exec(compile(src,'actual_1609_setup','exec'))
def trace(camera,x,y,hfov):
 c=np.array(camera['cameraWorldM']);fw=np.array(camera['forwardWorld'])
 fw/=np.linalg.norm(fw);W=world(fw);rot=W.to_track_quat('-Z','Y')
 h=.5*math.tan(math.radians(hfov)/2)*2
 direction=rot@Vector((x*h,y*h*s.render.resolution_y/s.render.resolution_x,-1));direction.normalize()
 origin=world(c);r0=origin.copy();hits=[]
 for i in range(10):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,origin,direction,distance=20000)
  if not hit:break
  mid=obj.data.polygons[idx].material_index if obj.type=='MESH' and idx<len(obj.data.polygons) and idx>=0 else None
  mat=obj.data.materials[mid].name if mid is not None and len(obj.data.materials)>mid else None
  hits.append({'name':obj.name,'materialId':mid,'materialName':mat,'worldM':[float(pt.x),float(pt.z),float(-pt.y)],'distanceM':float((pt-r0).length)})
  if obj.name=='1609 actual 118F single-skin candidate' and mid==4:
   origin=pt+direction*.002
  elif obj.name=='1609 transparent rendered north signage':
   origin=pt+direction*.002
  else:break
 return hits
rec={}
for key in ['north-near','northwest-wide','east-near','south-near','1555-exact-location']:
 c=q['cameras'][key];a=[]
 for x in [-.62,-.3,0.,.3,.62]:
  for y in [-.75,-.5,-.25,0,.25,.5,.75]:
   a.append({'imageX':x,'imageYUp':y,'hits':trace(c,x,y,c['horizontalFovDeg'])})
 rec[key]=a
(O/'post-glass-ray-audit-public.json').write_text(json.dumps(rec,indent=2))
from collections import Counter
for k,arr in rec.items():
 print(k,Counter([(a['hits'][-1]['name'],a['hits'][-1]['materialName']) if a['hits'] else ('no-hit',None) for a in arr]),flush=True)
