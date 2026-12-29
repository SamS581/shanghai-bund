"""Actual next-region ground/forward rays mapped to disconnected generic
proxy mesh components. Evidence only; no scene mutation beyond temporary
regional overlays. Verify erroneous mid-route obstacle before cleanup."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_proxy_cleanup_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_next_refined_deck_2004.py'))['build']()
D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();s=bpy.context.scene
o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;n=len(m.vertices);parent=list(range(n))
def rt(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for e in m.edges:
 a,b=e.vertices;aa=rt(a);bb=rt(b)
 if aa!=bb:parent[bb]=aa
groups={}
for i in range(n):groups.setdefault(rt(i),[]).append(i)
W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);hits=collections.defaultdict(list);other=collections.Counter()
def register(obj,ix,rec):
 if obj and obj.name==o.name and 0<=ix<len(m.polygons):hits[rt(int(m.polygons[ix].vertices[0]))].append(rec)
 elif obj:other[obj.name]+=1
for i in range(0,len(V),2):
 for k in (8,12,16,20,24):
  p=Vector(V[i,k,:]);a=p+Vector((0,0,4));hit,l,n,ix,obj,M=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8)
  if hit and obj.name not in ('2004 next corridor corridor refined upper promenade paving','2004 original corridor refined upper promenade paving'):register(obj,ix,dict(station=float(ss[i]),sample=k,kind='ground',hitLocation=list(l)))
  # Eye forward clearance from exact physical intended deck surface, not
  # incorrectly elevated hit atop a generic obstacle.
  eye=p+Vector((0,0,1.65))
  for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0))):
   hit,ll,nn,ix,ob,M=s.ray_cast(deps,eye,d,distance=.30)
   if hit:register(ob,ix,dict(station=float(ss[i]),sample=k,kind='eye',hitLocation=list(ll)))
i=len(V)//2;p=Vector(V[i,15,:]);hit,l,n,ix,obj,M=s.ray_cast(deps,p+Vector((0,0,4)),Vector((0,0,-1)),distance=10);failed=dict(station=float(ss[i]),groundObject=obj.name if hit else None,groundHit=list(l)if hit else None,groundTarget=list(p))
if hit:
 register(obj,ix,dict(station=float(ss[i]),sample=15,kind='failedWalkGround',hitLocation=list(l)))
 t=Vector(V[min(i+4,len(V)-1),15,:]-V[max(i-4,0),15,:]);t.z=-.035;t.normalize();hit,ll,nn,ix,ob,M=s.ray_cast(deps,l+Vector((0,0,1.65)),t,distance=30);failed['forwardObject']=ob.name if hit else None;failed['forwardDistanceM']=float((ll-(l+Vector((0,0,1.65)))).length)if hit else None
 if hit:register(ob,ix,dict(station=float(ss[i]),sample=15,kind='failedWalkForward',hitLocation=list(ll)))
out=[]
for k,rr in hits.items():
 ids=groups[k];v=W[ids];a=v.min(0);b=v.max(0);center=(a+b)/2;extent=b-a;i=int(np.argmin(np.linalg.norm(V[:,15,:2]-center[:2],axis=1)));d=V[i,-1]-V[i,0];t=float((center[:2]-V[i,0,:2])@d[:2]/max(.001,d[:2]@d[:2]));out.append(dict(root=k,vertices=ids,center=center.tolist(),extent=extent.tolist(),alongStation=float(ss[i]),crossFraction=t,observations=rr,qualifies=bool(max(extent[:2])<16 and 0<t<1.10 and b[2]>V[i,15,2]+.5)))
 print({k:v for k,v in out[-1].items()if k not in ('vertices','observations')},'rays',len(rr),flush=True)
rec=dict(object=o.name,meshVertices=len(m.vertices),failedWalk=failed,candidates=out,otherHits=dict(other),limits='Actual physical route ray hits, source photos required to qualify targeted removal; false positive at joined identical surfaces is not an obstacle.')
(R/'original-corridor-next-proxy-audit-private.json').write_text(json.dumps(rec,indent=2));print('failedWalk',failed,'otherHits',dict(other),flush=True)
