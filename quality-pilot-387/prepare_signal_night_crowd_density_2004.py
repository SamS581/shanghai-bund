"""Plan additional anonymous scenic scan instances where real nearby night
reference shows a dense promenade and current geometry has sparse coverage.
No person/identity reproduction; actual route remains clear."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];P=C[:,[0,2,1]];P[:,1]*=-1
D=json.load(open(R/'night-crowd-instance-layout-audit-private.json'));E=np.array([q['center'] for q in D['instances']]);em={q['name']:q for q in D['empties']};s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
cam=json.load(open(R/'night-reference-west-eye-pose-private.json'));c=np.asarray(cam['position']);Q=np.asarray(cam['frame']);_,_,_,f,k=cam['parameters']
def project(P):
 t=(P-c)@Q;u=t[...,:2]/t[...,2,None];u*=1+k*np.sum(u*u,axis=-1,keepdims=True)
 return np.array([504,378])+u*np.array([f,-f]),t[...,2]
old=[]
for q in D['instances']:
 pos=np.asarray(q['center']);pos[2]=q['bounds'][1][2]-.16;uv,z=project(pos)
 if z<=0 or not (0<uv[0]<1008 and 0<uv[1]<756):continue
 ray=Vector(pos-c);dist=ray.length;ray.normalize();hit,l,n,ix,o,ma=s.ray_cast(deps,Vector(c),ray,distance=dist+.15)
 if hit and (l-Vector(pos)).length<.7:old.append((float(z),q['parent']))
V=P[44:62];seg=np.linalg.norm(np.diff(V[:,:2],axis=0),axis=1);cum=np.r_[0,np.cumsum(seg)]
rng=np.random.default_rng(20261228);cands=[]
for station in np.arange(1.,cum[-1]-1.,1.4):
 j=int(np.clip(np.searchsorted(cum,station)-1,0,len(V)-2));a=(station-cum[j])/seg[j];v=(1-a)*V[j]+a*V[j+1];t=V[j+1]-V[j];t[2]=0;t/=np.linalg.norm(t);lat=np.array([-t[1],t[0],0.])
 for offset in (-4.2,-3.0,-2.0,2.0,3.0,4.2):
  pos=v+lat*(offset+rng.uniform(-.25,.25));origin=Vector((pos[0],pos[1],v[2]+2));g=None
  for _ in range(25):
   hit,l,n,ix,o,ma=s.ray_cast(deps,origin,Vector((0,0,-1)),distance=10)
   if not hit:break
   if n.z>.7 and any(x in o.name.lower()for x in ('upper path','upper promenade','upper deck','promenade paving')):
    g=np.array(tuple(l));break
   origin=l+Vector((0,0,-.025))
  if g is None:continue
  if np.linalg.norm(E[:,:2]-g[:2],axis=1).min()<1.15:continue
  if abs(g[2]-v[2]+4.)>1.3:continue
  blocked=False
  for z0 in (.25,.95,1.55):
   eye=Vector(g+[0,0,z0])
   for theta in np.arange(8)*np.pi/4:
    hit,l,n,ix,o,ma=s.ray_cast(deps,eye,Vector((np.cos(theta),np.sin(theta),0)),distance=.50)
    if hit:blocked=True;break
   if blocked:break
  if blocked:continue
  uv,z=project(g+[0,0,1.3])
  if z<5.0 or z>65 or not (40<uv[0]<970 and 200<uv[1]<650):continue
  ray=Vector(g+[0,0,1.3]-c);dist=ray.length;ray.normalize();hit,l,n,ix,o,ma=s.ray_cast(deps,Vector(c),ray,distance=dist-.45)
  if hit:continue
  cands.append(dict(position=g.tolist(),along=float(station),offset=float(offset),viewDepth=float(z),screenXY=uv.tolist(),tangent=t.tolist(),sort=float(rng.random())))
picked=[];bins=[(5,15,7),(15,30,12),(30,65,11)]
for lo,hi,limit in bins:
 pool=sorted([q for q in cands if lo<=q['viewDepth']<hi],key=lambda q:q['sort'])
 for q in pool:
  if len([v for v in picked if lo<=v['viewDepth']<hi])>=limit:break
  g=np.asarray(q['position'])
  if picked and min(np.linalg.norm(g[:2]-np.array(v['position'])[:2])for v in picked)<1.20:continue
  picked.append(q)
assets={}
for q in D['instances']:
 parent=q['parent']
 if parent not in em:continue
 e=em[parent];name=e['collection']
 if q['faces']>105000:continue
 assets[name]=q['faces']
assert len(assets)>=8
assign=[];usage=Counter()
for q in picked:
 p=np.asarray(q['position']);avail=[a for a in assets if all(v['collection']!=a or np.linalg.norm(p[:2]-np.asarray(v['position'])[:2])>10 for v in assign)]
 if not avail:avail=list(assets)
 a=min(avail,key=lambda x:(usage[x],rng.random()));usage[a]+=1;q['collection']=a;q['rotationZ']=float(rng.uniform(-np.pi,np.pi));q['scale']=float(rng.uniform(.96,1.04));assign.append(q)
out=dict(existingFrustumVisibleApprox=len(old),existingDepthBins={str((a,b)):sum(a<=x[0]<b for x in old)for a,b,_ in bins},candidateCount=len(cands),newVisitors=len(assign),routeClearanceM=2.,positions=assign,limits='Source16 actual dense pedestrian scene used for approximate population only; existing licensed anonymous scan instances, static poses and inferred individual placements; no person identification.')
(R/'night-crowd-density-infill-plan-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='positions'},flush=True)
