"""Existing actual renderable HSRD collection instances and mesh inventory.
Only anonymous placement/scale and object geometry, no image pixel reads."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-local-visitor-audit-1727';O.mkdir(exist_ok=True);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
def loc(v):return [float(v[0]),float(v[2]),-float(v[1])]
def mm(a):return [list(q)for q in a]
def match(o):return 'hsrd' in o.name.lower() or 'visitor' in o.name.lower() or 'scan' in o.name.lower()
roots=[]
for o in s.objects:
 if not match(o):continue
 row={'name':o.name,'type':o.type,'instanceType':o.instance_type,'collection':o.instance_collection.name if o.instance_collection else None,'hidden':o.hide_render,'originXYZ':loc(o.matrix_world.translation),'matrixWorld':mm(o.matrix_world),'scale':list(o.scale),'rotationXYZ':list(o.rotation_euler)}
 roots.append(row)
groups={}
for inst in dg.object_instances:
 ob=inst.object
 if not inst.is_instance:continue
 pa=inst.parent
 if not pa or not match(pa):continue
 if ob.type!='MESH':continue
 W=inst.matrix_world;v=np.array([loc(W@Vector(q))for q in ob.bound_box]);lo=v.min(0);hi=v.max(0);r=groups.setdefault(pa.original.name,{'rootName':pa.original.name,'members':[]})
 r['members'].append({'object':ob.original.name,'mesh':ob.data.name,'bboxMin':lo.tolist(),'bboxMax':hi.tolist(),'verts':len(ob.data.vertices)})
for k,r in groups.items():
 lo=np.min([q['bboxMin']for q in r['members']],axis=0);hi=np.max([q['bboxMax']for q in r['members']],axis=0);center=(lo+hi)/2;r['bboxMin']=lo.tolist();r['bboxMax']=hi.tolist();r['footXYZ']=[float(center[0]),float(lo[1]),float(center[2])];r['height']=float(hi[1]-lo[1])
rep={'roots':roots,'groups':groups,'matchingDataObjects':len([o for o in bpy.data.objects if match(o)]),'matchingCollections':[c.name for c in bpy.data.collections if 'hsrd' in c.name.lower()or'visitor' in c.name.lower()],'limits':'Anonymous scene asset inventory, not photo-derived identities.'}
(O/'actual-visitor-instances-private.json').write_text(json.dumps(rep,indent=2));pub={'rootCount':len(roots),'instanceGroupCount':len(groups),'uniqueCollections':len(set(q['collection']for q in roots if q['collection'])),'types':{x:sum(q['type']==x for q in roots)for x in set(q['type']for q in roots)},'sampleRoot':roots[:2],'sampleGroup':list(groups.values())[:1]};(O/'actual-visitor-instances-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2),flush=True)
