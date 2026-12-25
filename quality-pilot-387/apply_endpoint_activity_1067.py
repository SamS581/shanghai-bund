"""Optional source-conditioned exterior visual crowd and physical foliage.
Use generic existing licensed person/tree analogues, not captured identities.
No population claim, all placements beyond original navigation. Test only."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector,Euler
p=Path.cwd()/'quality-pilot-387/endpoint-surface-1052'
replaceMeasured=os.environ.get('BUND_MEASURED_FOLIAGE_REPLACE')=='1'
veg=json.load(open(p/'endpoint-tree-context-1068-public.json'))['directions'];rng=np.random.default_rng(1067)
existing=[o for o in bpy.data.objects if o.instance_collection and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')) and not o.hide_render]
scan={o.instance_collection.name:o.instance_collection for o in existing if 'HSR' in o.instance_collection.name and 'Rocketbox' not in o.instance_collection.name}
assert len(scan)>=10,len(scan)
occ=[(o.matrix_world.translation.x,-o.matrix_world.translation.y,o.instance_collection.name) for o in existing];objects=[];human=[];trees=[];tiers=[]
# Search existing reusable authored tree collection, validate actual bounding
# box scale. This doesn't copy new external assets.
templates=[]
for co in bpy.data.collections:
 label=co.name.lower()
 if not any(k in label for k in ('jacaranda','tree template','tree lod','botanical tree','tree asset')):continue
 if any(k in label for k in ('instance','canopy group','street row','all trees')):continue
 B=[]
 for o in co.all_objects:
  if o.type=='MESH' and len(o.data.vertices):B.extend([o.matrix_world@Vector(v)-co.instance_offset for v in o.bound_box])
 if not B:continue
 A=np.array(B);lo=A.min(0);hi=A.max(0);h=hi[2]-lo[2];w=max(hi[0]-lo[0],hi[1]-lo[1])
 if 2<h<25 and 1.5<w<25:templates.append((co,(lo+hi)/2,lo[2],h))
# Robust fallback: existing 3-D twig collections plus 3D physically shaped
# ellipsoidal crown cells, visible stems. No billboards or source pixels.
twig=[]
for i in range(3):
 co=bpy.data.collections.get('measured foliage twig template 482 '+str(i))
 if co:
  B=[]
  for o in co.all_objects:
   if o.type=='MESH':B.extend([o.matrix_world@Vector(v)-co.instance_offset for v in o.bound_box])
  if B:
   A=np.array(B);ex=np.ptp(A,axis=0);twig.append((co,max(ex[0],ex[1],.05)))
print('1067 tree templates',[(q[0].name,round(float(q[3]),2)) for q in templates],'twig',len(twig),flush=True)
stone=bpy.data.materials.get('stone structure');bark=bpy.data.materials.get('759 plane-tree bark analogue') or stone
def box_strip(name,z,X0,X1,bottom,top,ma):
 V=np.stack([np.c_[X0,bottom,z],np.c_[X1,bottom,z],np.c_[X1,top,z],np.c_[X0,top,z]],1).reshape(-1,3);F=[]
 for i in range(len(z)-1):
  for j in range(4):F.append((i*4+j,i*4+(j+1)%4,(i+1)*4+(j+1)%4,(i+1)*4+j))
 F.extend([(0,1,2,3),tuple(range(len(V)-1,len(V)-5,-1))]);m=bpy.data.meshes.new(name);m.from_pydata((V[:,[0,2,1]]*[1,-1,1]).tolist(),[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);m.materials.append(ma);objects.append(o);return o
for direction,target in [('north',100),('south',155)]:
 t=np.asarray(json.load(open(p/(direction+'-applied-1053-private.json')))['stationsM']);z0=t[0,0];dist=abs(t[:,0]-z0);sign=-1 if direction=='north' else 1
 D=np.load(p/(direction+'-crowd-1060-private.npz'));S=D['smoothedOccupancy'];Z=D['distanceM'];F=D['lateralFraction'];eligible=D['eligibleViews'];pts=[]
 # Insertion outside captured envelope, with positive spacing to existing
 # people. Source coverage is relative only, target cap is a design choice.
 for i,z in enumerate(Z):
  if not 1.5<z<82:continue
  for j,f in enumerate(F):
   if eligible[i,j]<2 or f<.09 or f>.92:continue
   a=max(.001,float(S[i,j]))**1.2
   pts.append((-math.log(max(rng.random(),1e-9))/a,i,j))
 for _,i,j in sorted(pts):
  if len([q for q in human if q['direction']==direction])>=target:break
  dz=float(Z[i]+rng.uniform(-.28,.28));z=z0+sign*dz;w=float(np.interp(dz,dist,t[:,1]));e=float(np.interp(dz,dist,t[:,2]));y=float(np.interp(dz,dist,t[:,3]));x=w+(e-w)*float(F[j])+rng.uniform(-.12,.12)
  if x<w+.75 or x>e-.75 or any((x-a)**2+(z-b)**2<.80**2 for a,b,_ in occ):continue
  banned={k for a,b,k in occ if (x-a)**2+(z-b)**2<7**2};keys=[k for k in scan if k not in banned] or sorted(scan);k=keys[int(rng.integers(len(keys)))]
  o=bpy.data.objects.new(f'1067 {direction} anonymous exterior visitor {len(human):03d}',None);o.instance_type='COLLECTION';o.instance_collection=scan[k];bpy.context.collection.objects.link(o);o.location=(x,-z,y);s=float(rng.uniform(.90,1.08));o.scale=(s,)*3;o.rotation_euler.z=float(rng.choice([0,math.pi,math.pi/2,-math.pi/2],p=[.30,.30,.30,.10])+rng.uniform(-.4,.4));objects.append(o);occ.append((x,z,k));human.append({'direction':direction,'stationM':float(z),'xM':float(x),'genericTemplate':k})
 # Northern source shows tiered seating on the west (outside route);
 # repeat shallow three-tier stone profile, not exact seat identities.
 if direction=='north':
  zz=z0+sign*np.arange(1,62,1.5);dd=abs(zz-z0);W=np.interp(dd,dist,t[:,1]);Y=np.interp(dd,dist,t[:,3])
  for i in range(3):
   o=box_strip(f'1067 inferred exterior north stone tier {i}',zz,W-1.45*(i+1),W-1.45*i,Y-.05,Y+.26*(i+1),stone);tiers.append(o.name)
 # Planting strip supports vegetation beyond the end instead of floating
 # tree roots above the low generic context ground.
 zz=z0+sign*np.arange(.5,87,2.5);dd=abs(zz-z0);W=np.interp(dd,dist,t[:,1]);Y=np.interp(dd,dist,t[:,3]);box_strip(f'1067 inferred {direction} planted bank base',zz,W-11.5,W-0.45,np.full_like(Y,-4.35),Y+.15,bpy.data.materials.get('1053 planting dark soil') or stone)
 for q in next(a for a in veg if a['direction']==direction)['candidates']:
  dz=q['distanceM'];z=float(q['stationM']);x=float(np.interp(dz,dist,t[:,1])+q['offsetFromProposedWestM']);y=float(np.interp(dz,dist,t[:,3])+.15)
  h=float(rng.uniform(7.2,10.5) if direction=='south' else rng.uniform(6.7,9.1))
  if templates:
   co,c,lo,h0=templates[int(rng.integers(len(templates)))];s=h/h0;theta=float(rng.uniform(0,2*math.pi));rot=Euler((0,0,theta),'XYZ').to_matrix();a=rot@Vector((float(c[0]*s),float(c[1]*s),float(lo*s)))
   o=bpy.data.objects.new(f'1067 {direction} source-conditioned tree {len(trees)}',None);o.instance_type='COLLECTION';o.instance_collection=co;bpy.context.collection.objects.link(o);o.location=Vector((x,-z,y))-a;o.scale=(s,)*3;o.rotation_euler.z=theta;objects.append(o);method='existing generic tree asset'
  else:
   assert twig,'No existing botanical assets for safe inferred tree crown'
   # 3D twig clusters placed in bounded irregular ellipsoids, avoid
   # random cards. Root cylinder is physical trunk approximation.
   if replaceMeasured:
    # Same ten-sided tapered trunk without scene-wide operator updates.
    a=np.arange(10)*2*math.pi/10;v=[(float(r*math.cos(th)),float(r*math.sin(th)),zz) for zz,r in ((-h*.34,.18),(h*.34,.07)) for th in a];f=[(j,(j+1)%10,(j+1)%10+10,j+10) for j in range(10)]+[tuple(reversed(range(10))),tuple(range(10,20))];me=bpy.data.meshes.new('1067 equivalent trunk mesh');me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new(f'1067 {direction} approximate tree trunk {len(trees)}',me);bpy.context.collection.objects.link(o);o.location=(x,-z,y+h*.34)
   else:
    bpy.ops.mesh.primitive_cone_add(vertices=10,radius1=.18,radius2=.07,depth=h*.68,location=(x,-z,y+h*.34));o=bpy.context.object;o.name=f'1067 {direction} approximate tree trunk {len(trees)}'
   o.data.materials.append(bark);objects.append(o)
   for j in range(135):
    vec=rng.normal(size=3);vec/=np.linalg.norm(vec);r=rng.random()**.35
    pos=np.array([x,-z,y+h*.68])+vec*r*np.array([h*.34,h*.31,h*.35])
    co,ext=twig[int(rng.integers(len(twig)))];scale=float(rng.uniform(.83,1.4)/ext);rotation=Euler((rng.uniform(-.3,.3),rng.uniform(-.3,.3),rng.uniform(0,2*math.pi)),'XYZ')
    # Measured south foliage replaces inferred exterior twig instances. Keep
    # RNG draws and all visitor positions identical; north remains sparse.
    if replaceMeasured and direction=='south':continue
    o=bpy.data.objects.new(f'1067 {direction} twig {len(trees)} {j}',None);o.instance_type='COLLECTION';o.instance_collection=co;bpy.context.collection.objects.link(o);o.location=pos;o.scale=(scale,)*3;o.rotation_euler=rotation;objects.append(o)
   method='existing 3D twig analogues'
  trees.append({'direction':direction,'stationM':z,'xM':x,'approxHeightM':h,'sourceRelativeSupport':q['relativeVegetationCoverage'],'method':method})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o in objects:o.hide_render=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'endpoint-activity-1067-scene-public.json').write_text(json.dumps({'anonymousVisitors':len(human),'northVisitors':sum(q['direction']=='north' for q in human),'southVisitors':sum(q['direction']=='south' for q in human),'uniqueGenericTemplates':len(set(q['genericTemplate'] for q in human)),'visualTreeAnalogues':trees,'inferredNorthTiers':tiers,'replacedSparseSouthTwigInstances':replaceMeasured,'limits':'Design population cap, not measured counts. Relative training semantic evidence and generic licensed existing instances only. All new objects visual-only outside walk and optional dusk; no actual identity, exact tree survey or collision claim.'},indent=2));print('1067 visitors',len(human),'trees',len(trees),'objects',len(objects),flush=True)
