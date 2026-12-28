"""Find a real supported side lane for one non-looping motion-capture pilot.
Keep the active central walking corridor clear; check ground, nearby scanned
visitors and actual scene geometry across every sampled pose."""
from pathlib import Path
import numpy as np,json
import bpy
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'cc0-animated-visitors';q=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=q['C'][:,[0,2,1]]*np.array([1,-1,1]);D=np.load(P/'100STYLE-neutral-straight-clip.npz');J=list(D['names']);V=D['positions'][::3];O=np.load(P/'scan-leg-mocap-contact-corrected.npz')['rootCorrection'];root=V[:,0];right=V[0,J.index('RightHip')]-V[0,J.index('LeftHip')];right[1]=0;right/=np.linalg.norm(right);forward=np.cross([0,1,0],right);basis=np.column_stack([right,forward,[0,1,0]]);move=(root-root[0])@basis;move=move[:,:2]+O;assert len(move)==48
s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();people=[]
for inst in deps.object_instances:
 if inst.object.type!='MESH' or not ('hsrd' in inst.object.name.lower()):continue
 if inst.parent and inst.parent.hide_render:continue
 a=np.array([tuple(inst.matrix_world@Vector(v))for v in inst.object.bound_box]);center=(a.min(0)+a.max(0))/2;people.append(center[:2])
people=np.array(people);print('existing visitor centers',len(people),flush=True)
def ground(xy):
 loc=Vector((xy[0],xy[1],5.))
 for _ in range(35):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
  if not ok:return None
  if n.z>.65 and any(k in o.name.lower()for k in('upper path','upper promenade','upper deck','promenade paving')):return np.array(l)
  loc=l+Vector((0,0,-.02))
 return None
candidates=[];cam=C[52,:2]
for i in range(45,83):
 tangent=C[i+1,:2]-C[i-1,:2];tangent/=np.linalg.norm(tangent)
 for offset in (-3.8,-2.8,2.8,3.8):
  lat=np.array([tangent[1],-tangent[0]]);start=C[i,:2]+offset*lat
  for sign in (-1,1):
   f=tangent*sign;r=np.array([f[1],-f[0]]);xy=start+move[:,0,None]*r+move[:,1,None]*f
   dist=np.linalg.norm(xy[:,None,:]-people[None,:,:],axis=-1).min()
   if dist<.95:continue
   routeDist=np.linalg.norm(xy[:,None,:]-C[44:89,:2][None,:,:],axis=-1).min()
   if routeDist<1.6:continue
   G=[ground(p)for p in xy]; 
   if any(g is None for g in G):continue
   G=np.array(G)
   if np.ptp(G[:,2])>.25:continue
   clear=True
   for g in G[::6]:
    center=Vector(g)+Vector((0,0,.9))
    for direction in (r,-r,f,-f):
     vv=Vector((direction[0],direction[1],0));ok,l,n,ix,o,ma=s.ray_cast(deps,center,vv,distance=.47)
     if ok:clear=False;break
    if not clear:break
   if not clear:continue
   distance=float(np.linalg.norm(xy[len(xy)//2]-cam));score=abs(distance-9.)+.4/max(dist,.1)+.2*abs(abs(offset)-2.8)
   candidates.append(dict(score=float(score),routeIndex=i,offsetM=offset,forward=f.tolist(),right=r.tolist(),startXY=start.tolist(),ground=G.tolist(),rootXY=xy.tolist(),minPeopleDistanceM=float(dist),minRouteDistanceM=float(routeDist),viewDistanceM=distance,maxGroundVariationM=float(np.ptp(G[:,2]))))
candidates.sort(key=lambda q:q['score']);out=dict(candidateCount=len(candidates),selected=candidates[:1],limits='One 2.4s non-looping decorative walking pilot in a physically checked lateral lane, clear of active central route and existing static scan centers. No autonomous pedestrian navigation claim.')
(P/'mocap-walk-lane-plan.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='selected'},indent=2))
if candidates:print({k:v for k,v in candidates[0].items()if k not in ('ground','rootXY')},flush=True)
