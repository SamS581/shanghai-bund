"""Optional denser anonymous visitor scenario using existing measured
source aggregate person coverage, static physical paving, fixture/neighbor
clearance and actual source-camera visibility. Preserve a continuous
2.9m core around route center; side access may contain virtual visitors.
No change to walk geometry, no captured individual positions, exact
population, identity recognition or dynamic motion. Used only for
actual comparisons; existing optional crowd remains unchanged.
"""
import bpy,json,numpy as np,math,os,re
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'wide-edge-crowd-1180';out=d/'visible-density-1461';out.mkdir(exist_ok=True);D=np.load(d/'wide-occupancy-1180-private.npz');Z=D['Z'];X=D['X'];Y=D['Y'];P=D['occupancy'];G=D['inside']&(D['groundViews']>=3)&(D['semanticViews']>=4);L=D['L'];U=D['U'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(1461)
R=json.load(open(p/'assets/hsrd-1438/template-1443-public.json'));A={q['poseId']:q for q in json.load(open(p/'assets/hsrd-1438/wardrobe-orientation-1444-public.json'))['rows']};T=[q for q in R['templates'] if q['lod']=='lod2' and q.get('variant','original')=='original' and A[q['poseId']]['tentativeForwardQualified'] and bpy.data.collections.get(q['collection'])];assert len(T)>=14
m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses']if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);cam=np.array([q['cameraLocalM']for q in Q]);cam=cam[:,[0,2,1]]*[1,-1,1]
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def subject(s):
 m=re.search(r'HSR\d{4}',s);return m.group()if m else None
def poseid(s):
 m=re.search(r'HSR\d{4}-Body-\d{3}',s);return m.group()if m else None
prev=bpy.app.driver_namespace['apply_selected_923'];prev('dusk');bpy.context.view_layer.update();scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();existing=[o for o in bpy.data.objects if o.instance_collection and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','1181 anonymous')) and not o.hide_render];occ=[]
for o in existing:
 x,y,h=o.matrix_world.translation;name=o.instance_collection.name;occ.append((float(x),float(-y),float(h),subject(name),poseid(name),.36))
fixtures=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower()for k in ('lamp','bench','vendor','trash','planter','pier','stair guard','rail post','kiosk','seat','guard','directory')):continue
 b=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);span=np.ptp(b,axis=0)
 if span[0]>20 or span[1]>20 or span[2]<.18:continue
 fixtures.append((float(b[:,0].min()),float(b[:,0].max()),float(-b[:,1].max()),float(-b[:,1].min()),float(b[:,2].min()),float(b[:,2].max())))
def foot(x,z,y,r):
 y0=y+1.75;ok,loc,n,_,obj,_=scene.ray_cast(dg,Vector((x,-z,y0)),Vector((0,0,-1)),distance=2.3)
 if not ok or abs(loc.z-y)>.25 or n.z<.82 or not any(k in obj.name.lower()for k in ('paving','pavement','promenade','walkway')):return None
 for dx,dz in [(r,0),(-r,0),(0,r),(0,-r)]:
  ok2,L0,N0,_,ob,_=scene.ray_cast(dg,Vector((x+dx,-z-dz,y+.36)),Vector((0,0,-1)),distance=.76)
  if not ok2 or abs(L0.z-loc.z)>.16 or N0.z<.75 or not any(k in ob.name.lower()for k in ('paving','pavement','promenade','walkway')):return None
 return float(loc.z)
def visible(c,t):
 P0=Vector(c);T=Vector(t);v=T-P0;rem=v.length-.18;v.normalize()
 for _ in range(8):
  if rem<=0:return True
  hit,loc,n,i,o,mt=scene.ray_cast(dg,P0,v,distance=rem)
  if not hit:return True
  a=getattr(o,'original',o);nm=a.name.lower()
  # Anonymous figures are dynamic; skip them, but not static walls,
  # vegetation or other actual geometry. Hidden objects also skipped.
  if not (getattr(a,'hide_render',False) or any(k in nm for k in ('hsr','rocketbox','crowd','scanned visitor','anonymous standing','anonymous seated'))):return False
  dd=(loc-P0).length+.035;P0=loc+v*.035;rem-=dd
 return False
def core(x,z,r):
 c=float(np.interp(z,E[:,0],E[:,1]));return abs(x-c)-r>=1.45
def neighbors(x,z,h):return [(a,b,g,s,k,r)for a,b,g,s,k,r in occ if abs(h-g)<1.3 and (x-a)**2+(z-b)**2<25]
def choose(x,z,h):
 n=neighbors(x,z,h);d0=min([math.hypot(x-a,z-b)-r for a,b,_,_,_,r in n],default=10.);close={s for a,b,_,s,_,r in n if math.hypot(x-a,z-b)<2};nearpose={k for _,_,_,_,k,_ in n};east=float(np.interp(z,Z,U))-x;west=x-float(np.interp(z,Z,L));acts={'standing','phone','photographing'}if east<2.2 else {'standing','phone','walking'};valid=[]
 for q in T:
  id=q['poseId'];r=float(np.linalg.norm(np.array(q['originalDimensionsM'])[:2])*.5)+.04
  if q['activity'] not in acts or subject(id) in close or id in nearpose or d0<r+.10 or not core(x,z,r) or min(east,west)<r+.30:continue
  if any(a-r<x<b+r and c-r<z<d+r and e<h+1.8 and f>h+.12 for a,b,c,d,e,f in fixtures):continue
  valid.append((q,r))
 if not valid:return None
 # More photos at river edge, walking in broad promenade; retain pose
 # diversity and actual source garments. No source individual matching.
 return valid[int(rng.integers(len(valid)))]
co=bpy.data.collections.new('1461 optional visible anonymous density');scene.collection.children.link(co);new=[];planned=[];rows=[];reject={};bins=np.arange(Z[0],Z[-1]+24,24);weights=np.maximum(P,.003)**1.45;center=np.interp(Z,E[:,0],E[:,1]);M=G&(abs(X-center[:,None])>1.94)&(X> L[:,None]+.75)&(X<U[:,None]-.75)
maxNew=min(420,int(os.getenv('BUND_VISIBLE_DENSITY_MAX','330')));bands=[np.argwhere(M&(Z[:,None]>=a)&(Z[:,None]<b))for a,b in zip(bins[:-1],bins[1:])];bw=np.array([float(weights[c[:,0],c[:,1]].sum())for c in bands]);alloc=bw/max(bw.sum(),1e-9)*maxNew;target=np.floor(alloc).astype(int);target[np.argsort(-(alloc-target))[:maxNew-target.sum()]]+=1
for bi in np.argsort(-bw):
 accepted=0;c=bands[bi]
 if len(c)==0 or target[bi]==0:continue
 order=np.argsort(-np.log(np.maximum(rng.random(len(c)),1e-9))/weights[c[:,0],c[:,1]])
 for ix in order:
  if accepted>=target[bi] or len(planned)>=maxNew:break
  i,j=c[ix];x=float(X[i,j]+rng.uniform(-.12,.12));z=float(Z[i]+rng.uniform(-.18,.18));g=ground(x,z)
  ch=choose(x,z,g)
  if ch is None:reject['clearancePoseOrFixture']=reject.get('clearancePoseOrFixture',0)+1;continue
  q,r=ch;h=foot(x,z,g,min(r*.65,.20))
  if h is None:reject['surface']=reject.get('surface',0)+1;continue
  t=np.array([x,-z,h+1.12]);dist=np.linalg.norm(cam-t,axis=1);ci=np.flatnonzero((dist>4)&(dist<25)&(abs(cam[:,1]+z)<22));ci=ci[np.argsort(dist[ci])[:5]]
  # Actual active geometry visibility, not source people-level masks.
  nv=sum(visible(cam[c0],t)for c0 in ci[:3])
  if nv<1:reject['actualSceneOcclusion']=reject.get('actualSceneOcclusion',0)+1;continue
  id=q['poseId'];scale=float(rng.uniform(.92,1.045));v=np.asarray(A[id]['feetDirectionLocalXY']);a=math.atan2(v[1],v[0]);east=float(np.interp(z,Z,U))-x;heading=float(rng.normal(0,.23))if east<2.2 and q['activity']=='photographing' else float(rng.choice([math.pi/2,-math.pi/2])+rng.uniform(-.3,.3))if q['activity']=='walking' else float(rng.uniform(-math.pi,math.pi));planned.append((q['collection'],x,z,h,scale,heading-a));occ.append((x,z,h,subject(id),id,r));rows.append({'stationM':z,'poseId':id,'activity':q['activity'],'approxSceneVisibleTrainCameras':int(nv),'aggregateSourceCoverage':float(P[i,j]),'independentGroundViews':int(D['groundViews'][i,j]),'footResidualM':abs(g-h),'distanceFromRouteCenterM':abs(x-float(np.interp(z,E[:,0],E[:,1])))});accepted+=1
# Link all objects only after geometry ray checks, avoiding expensive
# dependency graph invalidation on each planned synthetic visitor.
for name,x,z,h,scale,yaw in planned:
 ob=bpy.data.objects.new(f'1461 anonymous visible density {len(new):03d}',None);ob.instance_type='COLLECTION';ob.instance_collection=bpy.data.collections[name];co.objects.link(ob);ob.location=(x,-z,h);ob.scale=(scale,)*3;ob.rotation_euler.z=yaw;ob.hide_render=True;new.append(ob)
def mode(m):
 prev(m)
 on=os.getenv('BUND_VISIBLE_DENSITY','0')=='1'
 for ob in new:ob.hide_render=not on
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'baselineExistingVisibleAnonymousVisitors':len(existing),'addedVisibleScenarioVisitors':len(new),'syntheticTotal':len(existing)+len(new),'actualCheckedFloorContactCount':len(rows),'distinctNewSourcePoses':len({q['poseId'] for q in rows}),'medianActualSceneVisibleTrainCameras':float(np.median([q['approxSceneVisibleTrainCameras']for q in rows]))if rows else 0.,'minimumAddedSideDistanceFromRouteCenterM':min([q['distanceFromRouteCenterM']for q in rows],default=0.),'reservedCenterPassageM':2.9,'rejections':reject,'limits':'Optional synthetic static density scenario using aggregate anonymized TRAIN source density and actual physical surface/visibility; no source identity/count/motion or collision-free interactive user guarantee. May occupy lateral promenade access; reserved central core and unchanged navigation geometry. Actual comparison required.'};(out/'visible-density-1461-public.json').write_text(json.dumps(rep,indent=2));(out/'placement-summary-1461-private.json').write_text(json.dumps(rows,indent=2));print('1461 actual scene checked density',rep,flush=True)
# Matched high detail only when actual same-pose source LOD was validated.
pairs={q['poseId']for q in R['pairedLODValidation']};near={q['poseId']:bpy.data.collections.get(q['collection'])for q in R['templates']if q['poseId'] in pairs and q['lod']=='lod1' and q.get('variant','original')=='original'};orig={ob.name:ob.instance_collection for ob in new}
def density_lod_1461(camera):
 count=0
 for ob,r in zip(new,rows):
  h=near.get(r['poseId']);on=h is not None and (ob.matrix_world.translation-camera).length<8
  ob.instance_collection=h if on else orig[ob.name];count+=int(on)
 return count
bpy.app.driver_namespace['density_lod_1461']=density_lod_1461
