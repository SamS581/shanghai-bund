"""Find ground-supported scenic lane for a captured closed walking path.
No user navigation changes or autonomous agents; avoid actual route and
existing scanned visitors at every captured frame."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'cc0-animated-visitors';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2,1]]*np.array([1,-1,1]);D=np.load(P/'scan-leg-mocap-loop-corrected.npz');move=D['rootXY'];assert len(move)==282 and np.linalg.norm(move[-1]-move[0])<1.e-5
s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();people=[]
for inst in deps.object_instances:
 if inst.object.type!='MESH' or not ('hsrd' in inst.object.name.lower() or 'subtle scan idle visitor' in inst.object.name.lower()):continue
 if inst.parent and inst.parent.hide_render:continue
 a=np.array([tuple(inst.matrix_world@Vector(v))for v in inst.object.bound_box]);center=(a.min(0)+a.max(0))/2;people.append(center[:2])
people=np.array(people);print('existing source visitor centers',len(people),flush=True)
def ground(xy):
 loc=Vector((xy[0],xy[1],5.))
 for _ in range(35):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
  if not ok:return None
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):return np.array(l)
  loc=l+Vector((0,0,-.02))
 return None
pre=[];mean=move.mean(0);local=move-mean;cam=C[52,:2]
for i in range(45,83):
 tangent=C[i+1,:2]-C[i-1,:2];tangent/=np.linalg.norm(tangent);lat=np.array([tangent[1],-tangent[0]])
 for offset in (-5.5,-4.7,-3.8,3.8,4.7,5.5):
  center=C[i,:2]+offset*lat
  for angle in np.linspace(0,2*np.pi,8,endpoint=False):
   ca,sa=np.cos(angle),np.sin(angle);f=np.array([ca*tangent[0]-sa*tangent[1],sa*tangent[0]+ca*tangent[1]]);r=np.array([f[1],-f[0]]);xy=center+local[:,0,None]*r+local[:,1,None]*f
   dist=np.linalg.norm(xy[::4,None,:]-people[None,:,:],axis=-1).min();route=np.linalg.norm(xy[::4,None,:]-C[44:89,:2][None,:,:],axis=-1).min()
   if dist<.98 or route<1.65:continue
   score=abs(np.linalg.norm(center-cam)-11)+.4/max(dist,.1)+.2*abs(abs(offset)-4.5);start=center-mean[0]*r-mean[1]*f
   pre.append((score,i,offset,angle,f,r,start,xy))
pre.sort(key=lambda q:q[0]);print('prefilter candidates',len(pre),flush=True);candidates=[]
for score,i,offset,angle,f,r,start,xy in pre[:500]:
 dist=np.linalg.norm(xy[:,None,:]-people[None,:,:],axis=-1).min();route=np.linalg.norm(xy[:,None,:]-C[44:89,:2][None,:,:],axis=-1).min()
 if dist<.95 or route<1.6:continue
 g=[ground(p)for p in xy[::8]]
 if any(v is None for v in g)or np.ptp(np.array(g)[:,2])>.25:continue
 clear=True
 for p in g:
  center=Vector(p)+Vector((0,0,.9))
  for direction in (r,-r,f,-f):
   vv=Vector((direction[0],direction[1],0));ok,*_=s.ray_cast(deps,center,vv,distance=.47)
   if ok:clear=False;break
  if not clear:break
 if not clear:continue
 G=[ground(p)for p in xy]
 if any(p is None for p in G):continue
 G=np.array(G)
 if np.ptp(G[:,2])>.25:continue
 candidates.append(dict(score=float(score),routeIndex=i,offsetM=offset,rotationRadians=float(angle),forward=f.tolist(),right=r.tolist(),startXY=start.tolist(),ground=G.tolist(),rootXY=xy.tolist(),minPeopleDistanceM=float(dist),minRouteDistanceM=float(route),maxGroundVariationM=float(np.ptp(G[:,2]))))
 if len(candidates)>=3:break
out=dict(candidateCount=len(candidates),prefilterCount=len(pre),selected=candidates[:1],limits='Captured approximately closed walk with bounded root/pose correction; actual ground and visitor clearances checked, no autonomous pathfinding or user navigation change.')
(P/'mocap-closed-walk-lane-plan.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='selected'},indent=2))
if candidates:print({k:v for k,v in candidates[0].items()if k not in ('ground','rootXY')},flush=True)
