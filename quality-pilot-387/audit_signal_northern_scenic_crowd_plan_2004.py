"""Actual mapped dry scenic pedestrian candidate grounding, occlusion,
and minimum static visitor spacing. Existing licensed anonymous scan
collections only; no matching a real person's identity.
No active route extension or navigation change."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=json.load(open(R/'northern-scenic-crowd-map-plan-private.json'));A=json.load(open(R/'night-crowd-instance-layout-audit-private.json'));C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2,1]]*np.array([1,-1,1]);em={q['name']:q for q in A['empties']};s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();people=[]
for inst in deps.object_instances:
 if inst.object.type!='MESH' or not ('hsrd' in inst.object.name.lower() or 'subtle scan idle visitor' in inst.object.name.lower()):continue
 if inst.parent and inst.parent.hide_render:continue
 a=np.array([tuple(inst.matrix_world@Vector(v))for v in inst.object.bound_box]);people.append((a.min(0)+a.max(0))/2)
people=np.array(people);assets={}
for q in A['instances']:
 parent=q['parent']
 if parent not in em:continue
 e=em[parent];name=e['collection']
 if q['faces']>25000 or not bpy.data.collections.get(name):continue
 if not ('hsrd' in q['object'].lower()):continue
 assets[name]=q['faces']
assert len(assets)>=4
# Each selected ground point is actual terrain/physical pavement support;
# avoid mapped roof, tree foliage, guard and lamp volumes entirely.
def ground(xy):
 loc=Vector((xy[0],xy[1],5.))
 for _ in range(25):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=13)
  if not ok:return None
  name=o.name.lower()
  if n.z>.65 and any(k in name for k in ('mapped terrain','mapped scenic gap promenade','public bank','public northern','raised bank','bank ribbon','upper promenade','promenade paving','continuous graded','upper path')):return np.array(l),'actual '+o.name
  if n.z>.6 and any(k in name for k in ('city proxy','building','water datum','roof')):return None
  loc=l+Vector((0,0,-.025))
 return None
rng=np.random.default_rng(20261228);picked=[];usage=Counter()
for lo,hi,limit in [(45,105,34),(105,165,42),(165,260,34)]:
 pool=sorted([q for q in Q if lo<=q['medianDepthM']<hi],key=lambda q:q['random'])
 earned=0
 for q in pool:
  if earned>=limit:break
  xy=np.array(q['positionXY'])
  if np.linalg.norm(C[44:89,:2]-xy,axis=1).min()<4.:continue
  if np.linalg.norm(people[:,:2]-xy,axis=1).min()<1.25:continue
  if picked and min(np.linalg.norm(xy-np.array(p['position'])[:2])for p in picked)<1.9:continue
  g=ground(xy)
  if g is None:continue
  p,groundObject=g;blocked=False
  for z0 in (.25,1.05,1.55):
   eye=Vector(p+[0,0,z0])
   for theta in np.arange(8)*np.pi/4:
    ok,*_=s.ray_cast(deps,eye,Vector((np.cos(theta),np.sin(theta),0)),distance=.50)
    if ok:blocked=True;break
   if blocked:break
  if blocked:continue
  choices=[a for a in assets if all(v['collection']!=a or np.linalg.norm(xy-np.asarray(v['position'])[:2])>12 for v in picked)]
  if not choices:choices=list(assets)
  a=min(choices,key=lambda a:(usage[a],rng.random()));usage[a]+=1;rotation=float(rng.uniform(-np.pi,np.pi));sc=float(rng.uniform(.94,1.04));picked.append(dict(position=p.tolist(),collection=a,scale=sc,rotationZ=rotation,depthBin=[lo,hi],groundObject=groundObject,medianTrainDark=q['medianTrainDark']));earned+=1
out=dict(candidateCount=len(Q),newVisitors=len(picked),distinctCollections=len(usage),minimumRouteClearanceM=4.,minimumVisitorSpacingM=1.9,positions=picked,limits='Source-photo broad crowd presence and actual mapped dry pedestrian terrain; anonymous existing scanned assets, static distant individuals inferred. No added walkable space.')
(R/'northern-scenic-crowd-actual-plan-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='positions'},flush=True)
