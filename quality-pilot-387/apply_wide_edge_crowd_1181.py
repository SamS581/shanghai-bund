"""Optional anonymous visual crowd on additional measured-ground-supported
promenade space, outside the conservative navigation corridor. Synthetic
licensed avatars, no real source tracking or count. Each standing foot
contact verified against actual scene paving; physical fixtures and existing
people excluded. Optional seated templates placed only on actual seat tops."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'wide-edge-crowd-1180';D=np.load(d/'wide-occupancy-1180-private.npz');Z=D['Z'];X=D['X'];Y=D['Y'];P=D['occupancy'];G=D['supported'];L=D['L'];U=D['U'];safeL=D['safeL'];safeU=D['safeU'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(1181)
m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def safe(x,z,r=.48):
 return x+r<float(np.interp(z,E[:,0],E[:,1]+E[:,2])) or x-r>float(np.interp(z,E[:,0],E[:,1]+E[:,3]))
existing=[o for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')) and o.instance_collection and not o.hide_render]
scan={o.instance_collection.name:o.instance_collection for o in existing if 'HSR' in o.instance_collection.name and 'Rocketbox' not in o.instance_collection.name}
assert len(scan)>=10,len(scan)
seat_templates=json.load(open(p/'assets/rocketbox-769/templates-771-public.json'))['templates'];seated={q['collection']:q for q in seat_templates if bpy.data.collections.get(q['collection'])}
occ=[];created=[];rows=[];reject={};foot_contact=[];fixtures=[]
for o in existing:
 loc=o.matrix_world.translation;occ.append((float(loc.x),float(-loc.y),float(loc.z),o.instance_collection.name))
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('lamp','bench','vendor','trash','planter','pier','stair guard','rail post','kiosk','seat','guard')):continue
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box]);span=np.ptp(bb,axis=0)
 if span[0]>20 or span[1]>20 or span[2]<.22:continue
 fixtures.append((float(bb[:,0].min()),float(bb[:,0].max()),float(-bb[:,1].max()),float(-bb[:,1].min()),float(bb[:,2].min()),float(bb[:,2].max()),o.name))
# Exact actual geometry snapshot, not new walk navigation. Current WIP
# restores dusk geometry; mode-specific visibility remains controlled later.
prev=bpy.app.driver_namespace['apply_selected_923'];prev('dusk');bpy.context.view_layer.update();scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
def hit_down(x,z,y0,dy):
 result,loc,n,ind,obj,mat=scene.ray_cast(dg,Vector((float(x),float(-z),float(y0))),Vector((0,0,-1)),distance=float(dy))
 return result,loc,n,ind,obj
def pavement(x,z,y,r=.0):
 # Only actual physical surface, not a sampled camera plane extrapolated
 # under a planter. AABB check covers nearby fixtures; ray test sees top.
 h,loc,n,ind,obj=hit_down(x,z,y+2.2,3.0)
 if not h or obj is None or abs(loc.z-y)>.30 or n.z<.85:return None
 name=obj.name.lower()
 if not ('paving' in name or 'pavement' in name or 'promenade' in name or 'walkway' in name):return None
 if r>0:
  for ax,az in [(r,0),(-r,0),(0,r),(0,-r)]:
   h2,loc2,n2,ind2,ob2=hit_down(x+ax,z+az,y+.36,.76)
   if not h2 or ob2 is None or abs(loc2.z-loc.z)>.16 or n2.z<.75:return None
   if not any(k in ob2.name.lower() for k in ('paving','pavement','promenade','walkway')):return None
 return float(loc.z)
def crowded(x,z,y,r=.82):
 return any((x-a)**2+(z-b)**2<r*r and abs(y-h)<1.0 for a,b,h,_ in occ)
def choice(x,z,y):
 near={n for a,b,h,n in occ if (x-a)**2+(z-b)**2<4.0**2 and abs(y-h)<2.0}
 far={n for a,b,h,n in occ if (x-a)**2+(z-b)**2<8.0**2 and abs(y-h)<2.0}
 k=[q for q in sorted(scan) if q not in far] or [q for q in sorted(scan) if q not in near]
 return k[int(rng.integers(len(k)))] if k else None
# Seated avatars only from physically present licensed Rocketbox templates.
# Candidate positions generated from actual modeled stone edge and individual
# timber benches; no source person is reconstructed. Contact height estimated
# from source pose library. Feet stay on correct adjacent pavement.
seat_candidates=[]
for ob in bpy.data.objects:
 nm=ob.name.lower()
 if ob.type!='MESH' or ob.hide_render or not ('751 fitted stone seating edge' in nm or ('bench' in nm and 'top' in nm)):continue
 bb=np.array([ob.matrix_world@Vector(v) for v in ob.bound_box]);x0,x1=bb[:,0].min(),bb[:,0].max();z0,z1=-bb[:,1].max(),-bb[:,1].min();top=bb[:,2].max()
 if '751 fitted stone seating edge' in nm:
  # Bent continuous ledge: cross-section from actual vertices in each z
  # slice, not a world AABB spanning the curved path.
  V=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);zz=-V[:,1]
  for z in np.arange(z0+.7,z1-.5,.95):
   vv=V[np.abs(zz-z)<.70]
   if len(vv)<4:continue
   top=float(np.quantile(vv[:,2],.95));up=vv[vv[:,2]>top-.085]
   if len(up)<2:continue
   x=float((up[:,0].min()+up[:,0].max())*.5)
   seat_candidates.append((x,z,top,ob.name))
 elif max(x1-x0,z1-z0)<8 and min(x1-x0,z1-z0)<2.1 and max(x1-x0,z1-z0)>.8:
  # Benches are predominantly along promenade; use the actual long axis.
  if z1-z0>=x1-x0:
   for z in np.arange(z0+.35,z1-.25,.91):seat_candidates.append(((x0+x1)*.5,z,top,ob.name))
  else:
   for x in np.arange(x0+.35,x1-.25,.91):seat_candidates.append((x,(z0+z1)*.5,top,ob.name))
rng.shuffle(seat_candidates);seat_count=0
for x,z,top,name in seat_candidates:
 if seat_count>=72 or not seated or not Z[0]<z<Z[-1] or not safe(x+.38,z,.55):continue
 g=ground(x,z);height=top-g
 if not .30<=height<=.60 or crowded(x,z,g,.78):continue
 # actual seat top at pelvis, actual adjacent ground at feet
 h,loc,n,ind,ob=hit_down(float(x),float(z),top+.28,.6)
 if not h or ob is None or ob.name!=name or abs(loc.z-top)>.12:continue
 feet=pavement(x+.48,z,g)
 if feet is None:continue
 choices=[q for q in seated.values() if .85<=(top-feet)/q['seatContactAboveFeetM']<=1.14]
 if not choices:continue
 rejectNames={n for a,b,h,n in occ if (x-a)**2+(z-b)**2<3.2**2}
 choices=[q for q in choices if q['collection'] not in rejectNames] or choices
 q=choices[int(rng.integers(len(choices)))];scale=(top-feet)/q['seatContactAboveFeetM'];o=bpy.data.objects.new(f'1181 anonymous seated {seat_count:03d}',None);o.instance_type='COLLECTION';o.instance_collection=bpy.data.collections[q['collection']];bpy.context.collection.objects.link(o);o.location=Vector((x,-z,feet));o.rotation_euler.z=math.pi/2+float(rng.uniform(-.14,.14));o.scale=(scale,)*3;o.hide_render=True;created.append(o);occ.append((x,z,feet,q['collection']));rows.append({'kind':'seated','stationM':float(z),'footY':feet,'seatContactErrorM':float(abs(feet+q['seatContactAboveFeetM']*scale-top)),'template':q['collection']});seat_count+=1
# Add density in previously excluded visually observed side-space. Keep count
# a synthetic scenario parameter, not estimated people count. No figure
# intrudes on the conservative corridor or collides with fixture volumes.
maxNew=int(os.getenv('BUND_WIDE_EDGE_MAX','300'));maxNew=max(0,min(420,maxNew))
weight=np.maximum(.005,P)**1.35
# Prevent all added people concentrating in very small rail or hedge zones.
bins=np.arange(Z[0],Z[-1]+20,20);areas=[];bandweights=[];allc=[]
for b0,b1 in zip(bins[:-1],bins[1:]):
 mask=G&(Z[:,None]>=b0)&(Z[:,None]<b1);c=np.argwhere(mask);allc.append(c);areas.append(len(c));bandweights.append(float(np.sum(weight[mask])))
alloc=np.array(bandweights);alloc=alloc/max(float(alloc.sum()),1e-9)*maxNew;counts=np.floor(alloc).astype(int);counts[np.argsort(-(alloc-counts))[:maxNew-int(counts.sum())]]+=1
stand_count=0;tested=0
for bi in np.argsort(-np.array(bandweights)):
 if counts[bi]<=0:continue
 candidates=allc[bi];order=np.argsort([-math.log(max(float(rng.random()),1e-9))/float(weight[i,k]) for i,k in candidates]);accepted=0
 for index in order:
  if accepted>=counts[bi] or stand_count>=maxNew:break
  i,k=candidates[index];x=float(X[i,k]+rng.uniform(-.12,.12));z=float(Z[i]+rng.uniform(-.19,.19));g=ground(x,z);tested+=1
  if not safe(x,z,.48) or not float(np.interp(z,Z,L))+.52<x<float(np.interp(z,Z,U))-.60:reject['boundary']=reject.get('boundary',0)+1;continue
  if crowded(x,z,g,.79):reject['person']=reject.get('person',0)+1;continue
  if any(a-.38<x<b+.38 and c-.38<z<d0+.38 and e<g+1.7 and f>g+.15 for a,b,c,d0,e,f,_ in fixtures):reject['fixture']=reject.get('fixture',0)+1;continue
  foot=pavement(x,z,g,.20)
  if foot is None:reject['actualGround']=reject.get('actualGround',0)+1;continue
  n=choice(x,z,foot)
  if n is None:reject['localTemplateDiversity']=reject.get('localTemplateDiversity',0)+1;continue
  edge=float(np.interp(z,Z,U))-x;west=x-float(np.interp(z,Z,L))
  if edge<1.8:yaw=float(rng.choice([math.pi/2,math.pi/2,0.,math.pi])+rng.uniform(-.27,.27))
  elif west<2.5:yaw=float(rng.choice([math.pi/2,math.pi/2,0.,math.pi,-math.pi/2])+rng.uniform(-.35,.35))
  else:yaw=float(rng.choice([0.,math.pi,math.pi/2,-math.pi/2],p=[.36,.36,.18,.10])+rng.uniform(-.4,.4))
  o=bpy.data.objects.new(f'1181 anonymous standing {stand_count:03d}',None);o.instance_type='COLLECTION';o.instance_collection=scan[n];bpy.context.collection.objects.link(o);o.location=Vector((x,-z,foot));o.rotation_euler.z=yaw;scale=float(rng.uniform(.91,1.055));o.scale=(scale,)*3;o.hide_render=True;created.append(o);occ.append((x,z,foot,n));rows.append({'kind':'standing','stationM':z,'lateralFromRouteM':x-float(np.interp(z,Z,D['cx'])),'footY':foot,'template':n,'semanticCoverage':float(P[i,k]),'independentGroundViews':int(D['groundViews'][i,k])});foot_contact.append(abs(foot-g));stand_count+=1;accepted+=1
print('1181 candidate placement',stand_count,seat_count,'rejections',reject,flush=True)
modes=set(os.getenv('BUND_WIDE_EDGE_MODES','dusk').split(','))
def mode(which):
 prev(which)
 for o in created:o.hide_render=which not in modes
bpy.app.driver_namespace['apply_selected_923']=mode
report={'priorVisibleAnonymous':len(existing),'standingAdded':stand_count,'seatedAdded':seat_count,'candidateTotal':len(existing)+len(created),'standingDistinctTemplates':len({q['template'] for q in rows if q['kind']=='standing'}),'seatedTemplatesAvailable':len(seated),'tests':tested,'rejections':reject,'maxStandingGroundPlaneResidualM':float(max(foot_contact,default=0.)),'minimumNewStaticGroundViewCount':int(min([q['independentGroundViews'] for q in rows if q['kind']=='standing'],default=0)),'modes':sorted(modes),'limits':'Synthetic licensed anonymous visual crowd, not captured identities, exact source counts, tracked motion, or certified navigation. Ground-supported placement outside conservative corridor, exact actual mesh foot/seat support, fixture and existing-body spacing checks. Dusk candidate unless explicit other mode, actual independent masks and translated walking view tests required.'};(d/'scene-1181-public.json').write_text(json.dumps(report,indent=2));(d/'placements-1181-private.json').write_text(json.dumps(rows,indent=2));print(json.dumps(report,indent=2),flush=True)
