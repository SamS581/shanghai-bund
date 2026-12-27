"""Check candidate canopy roots against current terrain/road objects and reusable tree mesh geometry.
No new vegetation or inferred exact roots yet."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-canopy-near-support-1888';O.mkdir(exist_ok=True)
plan=json.load(open(J/'signal-forward-canopy-near-plan-1888/canopy-plan-public.json'));a=np.array(plan['mastOriginXZ']);t=np.array(plan['alongXZ']);n=np.array(plan['riverwardXZ']);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update()
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(q):return [float(q[0]),float(q[2]),float(-q[1])]
def ground(p):
 ok,hit,no,idx,ob,mat=s.ray_cast(dg,w([p[0],25,p[1]]),Vector((0,0,-1)),distance=45.)
 if not ok:return None
 mi=ob.data.polygons[idx].material_index if ob.type=='MESH' and 0<=idx<len(ob.data.polygons) else None
 return {'Y':float(hit.z),'object':ob.name,'material':ob.data.materials[mi].name if mi is not None and mi<len(ob.data.materials) and ob.data.materials[mi]else None}
rows=[]
for q in plan['plan']:
 u=q['stationM'];hits=[]
 for d in np.arange(.75,13.75,1.0):
  p=a+t*u-n*d;g=ground(p)
  hits.append({'d':float(d),'xz':p.tolist(),'surface':g})
 rows.append({'stationM':u,'hits':hits})
protos=[]
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render or not ('1820 connected tree' in ob.name or '1820 irregular tree' in ob.name or '1729 main measured canopy' in ob.name or '1718 detailed source-fit' in ob.name):continue
 v=np.array([xyz(ob.matrix_world@Vector(p))for p in ob.bound_box]);q={'name':ob.name,'faces':len(ob.data.polygons),'bboxMinXYZ':v.min(0).tolist(),'bboxMaxXYZ':v.max(0).tolist()}
 if 'branches' in ob.name:
  vv=np.array([xyz(ob.matrix_world@p.co)for p in ob.data.vertices]);low=vv[vv[:,1]<vv[:,1].min()+.35];q['estimatedRootXYZ']=[float(np.median(low[:,0])),float(vv[:,1].min()),float(np.median(low[:,2]))]
 protos.append(q)
(O/'canopy-support-public.json').write_text(json.dumps({'limits':'Actual current modeled terrain and object ray supports, not survey. Proposed root distances along / inward from measured mast line.','rows':rows,'prototypeMeshes':protos},indent=2))
for q in rows:
 print('station',q['stationM'],[(h['d'],h['surface']['object']if h['surface']else None,round(h['surface']['Y'],2)if h['surface']else None,h['surface']['material']if h['surface']else None)for h in q['hits']])
print('prototypes',json.dumps(protos,indent=2))
