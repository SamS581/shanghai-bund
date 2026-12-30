"""Bounded read-only exact native cache audit: source-visible aggregate low row
versus existing rendered-visible geometry, occlusion and physical bed support.
No scene edits, render, inference of true plant rooting or source texture."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load(open(P/'CP1375-planter-native-probes-private.json'));Q=D['rules'];dep=bpy.context.evaluated_depsgraph_get()
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for a in c.children:r.update(vis(a,ok))
 return r
names=vis(s.collection)
def isveg(name):
 # Distinguish actual foliage from planting bed/ground context.
 return any(k in name.lower()for k in ('canopy','foliage','tree','shrub','leaf','hedge','vegetation','bush'))and not any(k in name.lower()for k in ('bed','soil','ground','planter wall','paving'))
def isbed(name):
 n=name.lower();return any(k in n for k in ('planting bed','planted bed','planter floor','soil','landward ground','landward terrain','garden ground','planting strip','planter soil','grass bed','landward strip'))and not any(k in n for k in ('wall','rail','road','walkway','paving'))
def first(O,d,dist,skipVeg=False):
 O=Vector(O);d=Vector(d).normalized();remain=dist
 for _ in range(60):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not o.hide_render and o.name in names and not(skipVeg and isveg(o.name)):
   return dict(name=o.name,point=list(loc),normal=list(n),face=int(ix),nativeVegetation=isveg(o.name),nativeBedNameGate=isbed(o.name),materials=[m.name for m in o.data.materials if m]if o.type=='MESH'else[])
  delta=(loc-O).length+.025;O=loc+d*.025;remain-=delta
  if remain<=0:return None
 return None
allpts=np.asarray([q['point']for c in D['cells']for q in c['points']]);lo=allpts.min(0);hi=allpts.max(0);objects=[]
for o in s.objects:
 if o.type!='MESH'or o.hide_render or o.name not in names:continue
 n=o.name.lower()
 if not(isveg(n)or any(k in n for k in ('plant','bed','landward','soil','seat','grass','terrain','retaining','border'))):continue
 b=np.asarray([list(o.matrix_world@Vector(v))for v in o.bound_box]);a,c=b.min(0),b.max(0)
 if np.any(c[:2]<lo[:2]-3)or np.any(a[:2]>hi[:2]+3):continue
 objects.append(dict(name=o.name,bounds=[a.tolist(),c.tolist()],vertices=len(o.data.vertices),nativeVegetation=isveg(o.name),nativeBedNameGate=isbed(o.name),materials=[m.name for m in o.data.materials if m]))
views=[];qualified=[]
for c in D['cells']:
 records=[];ground=[];cp={p['index']:p for p in c['points']};bothVisible=0;bothMissing=0
 for p in c['points']:
  point=np.asarray(p['point']);hits=[]
  for i in p['heldVisible']:
   O=np.array(D['cameras'][str(i)]);d=point-O;depth=np.linalg.norm(d);h=first(O,d,depth+6);delta=None if h is None else float(np.linalg.norm(np.array(h['point'])-O)-depth)
   status='missing-depth'if delta is None or delta>Q['nativeSameDepthToleranceM']else('nearer-occluder'if delta<-Q['nativeSameDepthToleranceM']else('same-depth-vegetation'if h['nativeVegetation']else'same-depth-other'));hits.append(dict(row=i,status=status,deltaM=delta,hit=h))
  visboth=len(hits)==len(D['cameras']);missing=visboth and all(x['status']=='missing-depth'for x in hits);bothVisible+=visboth;bothMissing+=missing;records.append(dict(index=p['index'],point=p['point'],hits=hits,bothHeldMissing=missing))
 for i in c['groundProbeIndices']:
  p=np.asarray(cp[i]['point']);hit=first(p+[0,0,.55],[0,0,-1],4.5,skipVeg=True);clear=None if hit is None else float(p[2]-hit['point'][2]);ok=bool(hit and hit['nativeBedNameGate']and hit['normal'][2]>.4 and Q['minGroundClearanceBelowObservedM']<=clear<=Q['maxGroundClearanceBelowObservedM']);ground.append(dict(index=i,point=p.tolist(),hit=hit,clearanceBelowObservedM=clear,qualifiesNamedPhysicalBed=ok))
 frac=bothMissing/max(1,bothVisible);groundFrac=sum(q['qualifiesNamedPhysicalBed']for q in ground)/max(1,len(ground));ok=bothVisible>=Q['minVisibleSourceRaysBoth']and frac>=Q['minBothHeldMissingFraction']and groundFrac>=Q['minGroundSupportFraction']
 summary=dict(stationCell=c['stationCell'],sourceVoxels=len(records),bothHeldVisible=bothVisible,bothHeldMissing=bothMissing,bothMissingFraction=frac,groundProbeCount=len(ground),namedGroundSupportFraction=groundFrac,passNativeGate=bool(ok),rayStatuses=dict(collections.Counter(x['status']for r in records for x in r['hits'])),groundNames=dict(collections.Counter(q['hit']['name']if q['hit']else 'miss'for q in ground)))
 views.append(dict(summary=summary,records=records,ground=ground));print(summary,flush=True)
 if ok:qualified.append(c['stationCell'])
out=dict(objects=objects,cells=views,qualifiedCells=qualified,limits='Render-visible named geometry first-hit approximation; alpha/true material visibility not modeled. Nearer occluders and existing same-depth vegetation preserved. Named ground support alone is modeled bed, not observed root. No geometry/asset/light changes or render.')
(P/'CP1375-planter-native-depth-ground-audit-private.json').write_text(json.dumps(out,indent=2));print('qualified cells',qualified,'objects',len(objects),flush=True)
