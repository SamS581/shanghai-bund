"""Cache-only native light/fixture duplicate and source-conditioned ground support.
No new light or fixture, no render."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'west-no14-street-lamps-frozen-private.json').open());H=json.load((P/'west-no14-street-lamps-held-validation-private.json').open());assert all(h['passHeld']for h in H)
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for a in c.children:r.update(vis(a,ok))
 return r
visible=vis(s.collection);dep=bpy.context.evaluated_depsgraph_get()
def ray_first(O,d,dist):
 O=Vector(O);d=Vector(d).normalized();remaining=dist
 for _ in range(35):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remaining)
  if not hit:return None
  if not o.hide_render and o.name in visible:
   mat=None
   if o.type=='MESH'and ix<len(o.data.polygons):
    i=o.data.polygons[ix].material_index
    if i<len(o.data.materials)and o.data.materials[i]:mat=o.data.materials[i].name
   return dict(name=o.name,point=list(loc),normal=list(n),material=mat)
  delta=(loc-O).length+.03;O=loc+d*.03;remaining-=delta
  if remaining<=0:return None
 return None
out=[]
for q in D['lamps']:
 p=np.array(q['point']);lights=[];fixtures=[]
 for o in s.objects:
  if o.hide_render or o.name not in visible:continue
  if o.type=='LIGHT':
   w=np.array(o.matrix_world.translation);d=np.linalg.norm(w-p);dxy=np.linalg.norm(w[:2]-p[:2])
   if dxy<=15:lights.append(dict(name=o.name,type=o.data.type,position=w.tolist(),distanceM=float(d),distanceXY=float(dxy),energy=o.data.energy,color=list(o.data.color),radius=getattr(o.data,'shadow_soft_size',None)))
  elif o.type=='MESH':
   n=o.name.lower()
   if not any(k in n for k in ('lamp','light','pole','lantern','fixture','street')):continue
   box=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);mi=box.min(0);ma=box.max(0);gap=np.linalg.norm(np.maximum(np.maximum(mi-p,p-ma),0));dxy=np.linalg.norm(np.maximum(np.maximum(mi[:2]-p[:2],p[:2]-ma[:2]),0))
   if dxy<=2.5:fixtures.append(dict(name=o.name,bounds=[mi.tolist(),ma.tolist()],distanceToGlobeBoxM=float(gap),distanceXY=float(dxy),materials=[m.name for m in o.data.materials if m]))
 # Ground rays exclude vegetation or poles only after explicitly observing first hit;
 # second ray starts below globe to distinguish top of fixture versus actual ground.
 probes=[]
 for dx,dy in [(0,0),(.25,0),(-.25,0),(0,.25),(0,-.25),(.75,0),(-.75,0),(0,.75),(0,-.75)]:
  hit=ray_first(p+np.array([dx,dy,-.2]),(0,0,-1),16)
  probes.append(dict(offset=[dx,dy],hit=hit,sourceHeightAboveHitM=float(p[2]-hit['point'][2])if hit else None))
 out.append(dict(name=q['name'],sourceGlobe=p.tolist(),nearNativeLights=sorted(lights,key=lambda a:a['distanceM']),nearNativeFixtures=sorted(fixtures,key=lambda a:a['distanceToGlobeBoxM']),downwardFirstHits=probes))
report=dict(lamps=out,limits='Exact rendered-visible native existing light/fixture and downward first-hit evidence. Ground may be vegetation/other mesh; source luminous position does not establish power or true vertical datum. No mutation or render.')
(P/'west-no14-native-lamp-audit-private.json').write_text(json.dumps(report,indent=2))
for x in out:print(x['name'],'native light',[(a['name'],round(a['distanceM'],2),a['energy'])for a in x['nearNativeLights'][:6]],'fixtures',[(a['name'],round(a['distanceToGlobeBoxM'],2))for a in x['nearNativeFixtures'][:6]],'down',[(p['hit']['name']if p['hit'] else None,round(p['sourceHeightAboveHitM'],2)if p['hit'] else None)for p in x['downwardFirstHits']],flush=True)
