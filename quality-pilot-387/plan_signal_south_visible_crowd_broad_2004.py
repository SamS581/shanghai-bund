"""Anonymous scenic population infill near the measured promenade end.
Use broad clothing/occupancy evidence from training photographs (74, 78, 80,
82, 84) and actual physical ground/obstacle/visitor clearance. No identities or
individual poses are recovered; reserved source pixels are never loaded.
Keep the existing walking route and captured motion entirely clear."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from PIL import Image
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];P=C[:,[0,2,1]]*np.array([1,-1,1]);s=bpy.context.scene
cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};train=(74,78,80,82,84);images={}
for i in train:
 q=cs[i];assert q['part']=='training';images[i]=np.asarray(Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").convert('RGB')).astype(np.float32)/255
s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();people=[]
for inst in deps.object_instances:
 if inst.object.type!='MESH' or not ('hsrd' in inst.object.name.lower() or 'subtle scan idle visitor' in inst.object.name.lower()):continue
 if inst.parent and inst.parent.hide_render:continue
 a=np.array([tuple(inst.matrix_world@Vector(v))for v in inst.object.bound_box]);people.append((a.min(0)+a.max(0))[:2]/2)
loop=json.load(open(R/'cc0-animated-visitors/mocap-closed-walk-lane-plan.json'))['selected'][0];people=np.vstack([np.asarray(people),np.asarray(loop['rootXY'])]);assert len(people)>100
D=json.load(open(R/'night-crowd-instance-layout-audit-private.json'));em={q['name']:q for q in D['empties']};assets={}
for q in D['instances']:
 if q['parent'] in em and q['faces']<=105000:assets[em[q['parent']]['collection']]=q['faces']
assert len(assets)>=8

def ground(xy):
 loc=Vector((xy[0],xy[1],5.))
 for _ in range(35):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
  if not ok:return None
  if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):return np.array(l)
  loc=l+Vector((0,0,-.02))
 return None

def project(i,W):
 q=cs[i];v=(W[[0,2,1]]*[1,1,-1]-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]

def evidence(i,g):
 u,z=project(i,g+[0,0,1.55]);v,_=project(i,g+[0,0,.17]);H,W=images[i].shape[:2]
 if not 3.0<z<85 or not (8<u[0]<W*.58 and H*.36<u[1]<H*.96 and 8<v[0]<W*.60 and v[1]<H*1.35):return None
 r=max(3,min(23,int(cs[i]['focalPx']*.28/z)));x=int((u[0]+v[0])/2);y0=max(0,int(u[1]));y1=min(H,int(v[1])+1)
 if y1-y0<6:return None
 a=images[i][y0:y1,max(0,x-r):min(W,x+r+1)];g0=a.mean(-1);dark=((g0<.42)&(g0>.025));return float(dark.mean()),float(z)

rng=np.random.default_rng(20261228);V=P[66:89];seg=np.linalg.norm(np.diff(V[:,:2],axis=0),axis=-1);cum=np.r_[0,np.cumsum(seg)];candidates=[]
for station in np.arange(1,cum[-1]-1,1.3):
 j=int(np.clip(np.searchsorted(cum,station)-1,0,len(V)-2));a=(station-cum[j])/max(seg[j],1e-6);v=(1-a)*V[j]+a*V[j+1];t=V[j+1]-V[j];t[2]=0;t/=np.linalg.norm(t);lat=np.array([-t[1],t[0],0.])
 for offset in (-5.1,-3.9,-2.7,2.7,3.9,5.1):
  pos=v+lat*(offset+rng.uniform(-.17,.17));g=ground(pos[:2])
  if g is None or np.linalg.norm(g[:2]-P[44:89,:2],axis=-1).min()<2.25 or np.linalg.norm(g[:2]-people,axis=-1).min()<1.25:continue
  # Actual ground and visible obstruction at torso/legs, irrespective of images.
  blocked=False
  for z0 in (.25,.95,1.55):
   eye=Vector(g+[0,0,z0])
   for theta in np.arange(8)*np.pi/4:
    hit,*_=s.ray_cast(deps,eye,Vector((np.cos(theta),np.sin(theta),0)),distance=.50)
    if hit:blocked=True;break
   if blocked:break
  if blocked:continue
  tr=[e for i in train if (e:=evidence(i,g)) is not None]
  if not tr:continue
  density=float(np.median([v[0]for v in tr]));depth=float(np.median([v[1]for v in tr]))
  if density<.16 or (depth>=30 and len(tr)<2):continue
  candidates.append(dict(position=g.tolist(),along=float(station),offset=float(offset),viewDepth=depth,trainingCount=len(tr),trainingDark=density,sort=float(rng.random())))
# Approximate crowd density, stratified by depth, not a reconstruction of people.
picked=[];bins=[(3.,15,12),(15,30,18),(30,85,24)]
for lo,hi,limit in bins:
 for q in sorted([q for q in candidates if lo<=q['viewDepth']<hi],key=lambda q:q['sort']-.20*q['trainingDark']):
  if len([v for v in picked if lo<=v['viewDepth']<hi])>=limit:break
  g=np.asarray(q['position']);
  if picked and min(np.linalg.norm(g[:2]-np.array(v['position'])[:2])for v in picked)<1.25:continue
  picked.append(q)
assign=[];usage=Counter()
for q in picked:
 p=np.asarray(q['position']);avail=[a for a in assets if all(v['collection']!=a or np.linalg.norm(p[:2]-np.asarray(v['position'])[:2])>12 for v in assign)]
 if not avail:avail=list(assets)
 a=min(avail,key=lambda x:(usage[x],rng.random()));usage[a]+=1;q['collection']=a;q['rotationZ']=float(rng.uniform(-np.pi,np.pi));q['scale']=float(rng.uniform(.96,1.04));assign.append(q)
out=dict(trainingRows=list(train),candidateCount=len(candidates),existingCenters=len(people),newVisitors=len(assign),depthBins={f'{a}-{b}':sum(a<=q['viewDepth']<b for q in assign)for a,b,_ in bins},positions=assign,limits='Approximate aggregate visual density; inferred placements and static licensed anonymous scans only, no individual trace or reserved pixels.')
(R/'south-visible-crowd-broad-plan-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='positions'},flush=True)
