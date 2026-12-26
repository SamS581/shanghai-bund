"""Optional anonymous simulated lower plaza pedestrians. The 1189 metric
stereo sidewalk test failed; 1190 uses source semantic evidence and mapped
road exclusion instead. Actual terrain mesh must support every foot and
foot-offset contact, no roadway, no crowd in the navigation envelope."""
import bpy,json,numpy as np,os,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'lower-street-crowd-1189';D=np.load(d/'mapped-lower-1190-private.npz');Z=D['Z'];X=D['X'];Y=D['Y'];G=D['good'];P=D['occupancy'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
rng=np.random.default_rng(1191);prev=bpy.app.driver_namespace['apply_selected_923'];prev('dusk');bpy.context.view_layer.update();s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
existing=[o for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','1181 anonymous')) and o.instance_collection and not o.hide_render];scan={o.instance_collection.name:o.instance_collection for o in existing if 'HSR' in o.instance_collection.name and 'Rocketbox' not in o.instance_collection.name};assert len(scan)>=10
occ=[(float(o.matrix_world.translation.x),float(-o.matrix_world.translation.y),float(o.matrix_world.translation.z),o.instance_collection.name) for o in existing];fixtures=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('lamp','bench','vendor','trash','planter','pier','stair','rail post','kiosk','seat','guard','tree','bollard')):continue
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box]);span=np.ptp(bb,axis=0)
 if span[0]>20 or span[1]>20 or span[2]<.22:continue
 fixtures.append((float(bb[:,0].min()),float(bb[:,0].max()),float(-bb[:,1].max()),float(-bb[:,1].min()),float(bb[:,2].min()),float(bb[:,2].max())))
def contact(x,z,y,r=.22):
 def ray(a,b,top,depth):
  hit,loc,n,_,o,_=s.ray_cast(dg,Vector((a,-b,top)),Vector((0,0,-1)),distance=depth)
  if not hit or o is None or n.z<.85:return None
  nm=o.name.lower()
  if any(k in nm for k in ('road','carriageway','asphalt','rail','roof','building','water','retaining','planter','tree','step','stair')) and 'lower street context' not in nm:return None
  if not any(k in nm for k in ('lower street context','actual west land underlying','sidewalk','plaza','pavement','paving','pedestrian apron')):return None
  return float(loc.z),o.name
 a=ray(x,z,y+1.5,3.5)
 if a is None or abs(a[0]-y)>.80:return None
 for dx,dz in [(r,0),(-r,0),(0,r),(0,-r)]:
  b=ray(x+dx,z+dz,a[0]+.27,.6)
  if b is None or abs(a[0]-b[0])>.14:return None
 return a
def choice(x,z,y):
 near={n for a,b,h,n in occ if (x-a)**2+(z-b)**2<5**2 and abs(y-h)<2}
 allowed=[n for n in sorted(scan) if n not in near];return allowed[int(rng.integers(len(allowed)))] if allowed else None
maxNew=min(420,max(0,int(os.getenv('BUND_LOWER_CROWD_MAX','300'))));weights=np.maximum(P,.01)**1.25;bands=np.arange(Z[0],Z[-1]+20,20.);cells=[];w=[]
for a,b in zip(bands[:-1],bands[1:]):
 mask=G&(Z[:,None]>=a)&(Z[:,None]<b);cells.append(np.argwhere(mask));w.append(float(weights[mask].sum()))
alloc=np.asarray(w)*maxNew/max(1e-8,sum(w));counts=np.floor(alloc).astype(int);counts[np.argsort(-(alloc-counts))[:maxNew-int(counts.sum())]]+=1
placed=[];reject={};defers=[]
def no(reason):reject[reason]=reject.get(reason,0)+1
for bi in np.argsort(-np.array(w)):
 C=cells[bi]
 if counts[bi]==0 or not len(C):continue
 order=sorted(range(len(C)),key=lambda j:-math.log(max(float(rng.random()),1e-9))/float(weights[tuple(C[j])]))
 accepted=0
 for j in order:
  if accepted>=counts[bi] or len(placed)>=maxNew:break
  ix,iy=C[j];x=float(X[ix,iy]+rng.uniform(-.15,.15));z=float(Z[ix]+rng.uniform(-.15,.15));y=float(Y[ix,iy])
  if x<float(np.interp(z,Z,D['roadEast']))+1.4 or x>float(np.interp(z,Z,D['L']))-2.2 or x>float(np.interp(z,E[:,0],E[:,1]+E[:,2]))-1.:no('routeOrRoad');continue
  if any((x-a)**2+(z-b)**2<.79**2 and abs(y-h)<1.2 for a,b,h,_ in occ):no('bodySpacing');continue
  if any(a-.45<x<b+.45 and c-.45<z<e+.45 and f<y+1.7 and g>y+.15 for a,b,c,e,f,g in fixtures):no('fixture');continue
  ft=contact(x,z,y)
  if ft is None:no('actualGround');continue
  foot,nm=ft;n=choice(x,z,foot)
  if n is None:no('templateDiversity');continue
  occ.append((x,z,foot,n));scale=float(rng.uniform(.91,1.055));yaw=float(rng.choice([0,math.pi,math.pi/2,-math.pi/2],p=[.35,.35,.15,.15])+rng.uniform(-.4,.4));defers.append((x,z,foot,n,scale,yaw))
  placed.append({'stationM':z,'lateralFromRouteM':x-float(np.interp(z,E[:,0],E[:,1])),'footY':foot,'surface':nm,'estimatedGroundResidualM':abs(foot-y),'semanticViews':int(D['semanticViews'][ix,iy]),'template':n});accepted+=1
created=[]
for i,(x,z,y,n,scale,yaw) in enumerate(defers):
 o=bpy.data.objects.new(f'1191 anonymous lower plaza {i:03d}',None);o.instance_type='COLLECTION';o.instance_collection=scan[n];bpy.context.collection.objects.link(o);o.location=Vector((x,-z,y));o.rotation_euler.z=yaw;o.scale=(scale,)*3;o.hide_render=True;created.append(o)
def mode(m):
 prev(m)
 for o in created:o.hide_render=(m!='dusk')
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'placed':len(created),'templates':len({x['template'] for x in placed}),'reject':reject,'surfaceCounts':{nm:sum(x['surface']==nm for x in placed) for nm in sorted({x['surface'] for x in placed})},'limits':'Anonymous simulated context on actual modeled lower plaza surfaces; source-image aggregate semantic coverage, inferred terrain grade (not independently measured), excluded mapped road and walking envelope. Not a population count or certified lower navigation.'}
(d/'scene-1191-public.json').write_text(json.dumps(rep,indent=2));(d/'placements-1191-private.json').write_text(json.dumps(placed,indent=2));print('1191',json.dumps(rep,indent=2),flush=True)
