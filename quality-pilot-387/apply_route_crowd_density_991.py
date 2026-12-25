"""Optional broad anonymous dusk crowd candidate. Relative source mask
occupancy controls per-station group density, not exact attendance or
identity. Existing licensed generic scan assets only, no source people.
Maintain an unobstructed central strip for new bodies; existing crowd
and final interactive avoidance remain separately relevant."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'route-crowd-990';D=np.load(d/'occupancy-990-private.npz');E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Z=D['stations'];P=D['smoothedOccupancy'];O=D['offsets'];center=D['centerX']
m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
# Active anonymous visible standing/walking collections. Seated asset
# instances must not be used on the open walkway.
existing=[o for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')) and o.instance_collection and not o.hide_render]
scan={o.instance_collection.name:o.instance_collection for o in existing if 'HSR' in o.instance_collection.name and 'Rocketbox' not in o.instance_collection.name}
assert len(scan)>=10,len(scan);rng=np.random.default_rng(991);occ=[]
for o in existing:
 loc=o.matrix_world.translation;occ.append((float(loc.x),float(-loc.y),float(loc.z),o.instance_collection.name))
bands=np.arange(Z[0],Z[-1]+20,20);before=np.histogram([v[1] for v in occ],bands)[0]
# Relative occupancy normalized only to the current hypothetical population.
# Add at most 180 people globally across high-coverage bands, not a claim
# of measured count. Group patterns are seeded and intentionally not copied.
bandWeight=[];groups=[]
for j in range(len(bands)-1):
 ii=(Z>=bands[j])&(Z<bands[j+1]);base=P[ii].mean();bandWeight.append(float(base))
 # Candidate target handles modest density boost, avoiding very low-
 # occupancy stretches. Existing count is often higher than target there.
 desired=max(0,min(18,int(np.rint(16+48*base))-int(before[j])))
 groups.append(desired)
added=[];objects=[];maxNew=180
# Existing actual physical fixture bounds, checked before any insert.
fixtures=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('lamp','bench','vendor','trash', 'planter','pier','stair guard','rail post',' kiosk')):continue
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box]);span=np.ptp(bb,axis=0)
 if span[0]>20 or span[1]>20 or span[2]<.3:continue
 fixtures.append((float(bb[:,0].min()),float(bb[:,0].max()),float(-bb[:,1].max()),float(-bb[:,1].min()),float(bb[:,2].min()),float(bb[:,2].max())))
# Spread capped increase proportionally across the route rather than adding
# all figures to the first few crowded regions.
if sum(groups)>maxNew:
 ideal=np.array(groups,dtype=float)*maxNew/sum(groups);alloc=np.floor(ideal).astype(int);left=maxNew-int(alloc.sum());alloc[np.argsort(-(ideal-alloc))[:left]]+=1;groups=alloc.tolist()
# Weighted lottery of available cells outside central +/-1.25 m, plus
# adjacent pair/group placement. Min separation accounts for 0.7m scans.
def clear(x,z,y,scale=1.):
 c=float(np.interp(z,E[:,0],E[:,1]));lo=float(np.interp(z,E[:,0],E[:,2]));hi=float(np.interp(z,E[:,0],E[:,3]))
 if not (c+lo+.42<=x<=c+hi-.42 and abs(x-c)>=1.67):return False
 if not np.isfinite(y):return False
 if any(a-.36<x<b+.36 and c-.36<z<d+.36 and e<y+1.6 and f>y+.17 for a,b,c,d,e,f in fixtures):return False
 if any((x-a)**2+(z-b)**2<.83**2 and abs(y-h)<.9 for a,b,h,_ in occ):return False
 return True
def choose_scan(x,z,y):
 # Avoid repeated clothing/poses within 8m of all existing and new.
 reject={name for a,b,h,name in occ if (x-a)**2+(z-b)**2<8.**2 and abs(y-h)<2.}
 keys=[k for k in scan if k not in reject] or sorted(scan)
 return keys[int(rng.integers(len(keys)))]
for j in sorted(range(len(groups)),key=lambda j:bandWeight[j],reverse=True):
 count=0
 if not groups[j]:continue
 ii=np.flatnonzero((Z>=bands[j]+.3)&(Z<bands[j+1]-.3))
 cells=[]
 for i in ii:
  for k,dx in enumerate(O):
   if abs(dx) not in [1.9,2.8]:continue
   weight=max(.001,float(P[i,k]))**1.2
   cells.append((-math.log(max(rng.random(),1e-9))/weight,i,k))
 for _,i,k in sorted(cells):
  if count>=groups[j] or len(added)>=maxNew:break
  z=float(Z[i]+rng.uniform(-.28,.28));x=float(np.interp(z,Z,center)+O[k]+rng.uniform(-.13,.13));y=ground(x,z)
  if not clear(x,z,y):continue
  # One primary, then nearby companion in same side lane if there is space.
  for j0 in range(2 if rng.random()<.68 else 1):
   if j0:
    z+=float(rng.choice([-1.,1.])*rng.uniform(.85,1.22));x=float(np.interp(z,Z,center)+O[k]+rng.uniform(-.18,.18));y=ground(x,z)
    if not (bands[j]<=z<bands[j+1]) or not clear(x,z,y):continue
   if count>=groups[j] or len(added)>=maxNew:break
   n=choose_scan(x,z,y);o=bpy.data.objects.new(f'991 anonymous dusk visitor {len(added):03d}',None);o.instance_type='COLLECTION';o.instance_collection=scan[n];bpy.context.collection.objects.link(o);o.location=Vector((x,-z,y));scale=float(rng.uniform(.92,1.06));o.scale=(scale,)*3
   # Mix longitudinal traffic with view-facing stationary groups; generic
   # pose orientation, no simulation of a real captured person.
   yaw=float(rng.choice([0,math.pi,math.pi/2,-math.pi/2],p=[.30,.30,.32,.08])+rng.uniform(-.42,.42));o.rotation_euler.z=yaw;o.hide_render=True;o['991 optional crowd']=True
   occ.append((x,z,y,n));added.append({'stationM':z,'offsetM':x-float(np.interp(z,E[:,0],E[:,1])),'template':n,'scale':scale});objects.append(o);count+=1
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o in objects:o.hide_render=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
after=np.histogram([v[1] for v in occ],bands)[0]
report={'existingVisible':len(existing),'existingScanTemplates':len(scan),'added':len(added),'candidateTotalDuskAnonymous':len(existing)+len(added),'newUniqueTemplates':len(set(q['template'] for q in added)),'minimumAbsNewCenterOffsetM':float(min((abs(q['offsetM']) for q in added),default=0.)),'per20MBands':[{'zStartM':float(bands[i]),'sourceRelativeCoverage':bandWeight[i],'existing':int(before[i]),'candidate':int(after[i])} for i in range(len(before))],'limits':'Optional synthetic static dusk crowd. New figures maintain central strip and local 0.83m separation; not a collision-certified final pedestrian runtime, exact attendance estimate or actual source identity. Day/night unchanged until actual testing.'};(d/'scene-991-public.json').write_text(json.dumps(report,indent=2));print('991 crowd',report['existingVisible'],report['added'],report['newUniqueTemplates'],flush=True)
