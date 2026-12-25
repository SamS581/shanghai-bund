"""Optional anonymous central crowd simulation based on relative person
semantic occupancy. Actual generic rigged Rocketbox seated pose templates
and previously licensed HSRD photogrammetry standing scans; no individual
from the Bund photography is reconstructed. Keep the conservative walk
envelope clear; no claim of exact real occupancy or dynamics."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';P=p/'assets/rocketbox-769';D=json.load(open(P/'templates-771-public.json'));lib=P/'seated-templates-771.blend';wanted=[q['collection'] for q in D['templates']]
with bpy.data.libraries.load(str(lib),link=False) as (a,b):
 assert all(x in a.collections for x in wanted);b.collections=wanted
templates={q['collection']:q for q in D['templates']};cols={c.name:c for c in b.collections if c};S=np.load(p/'central-garden-747/seat-profile-748-private.npz')['profile'];A=np.load(p/'central-crowd-769/occupancy-private.npz');zv=A['stations'];prob=A['probabilities'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);rng=np.random.default_rng(773);rows=[];existing=[o for o in bpy.data.objects if o.name.startswith('crowd CC0') and o.instance_collection and not o.hide_render];occ=[np.array(o.location) for o in existing]
def seat(z):return (float(np.interp(z,S[:,0],S[:,1])),float(np.interp(z,S[:,0],S[:,2])),float(np.interp(z,S[:,0],S[:,3])))
def clear(x,z,extent=.35):
 x0=np.interp(z,E[:,0],E[:,1]);lo=np.interp(z,E[:,0],E[:,2]);return x+extent < x0+lo-.18
def check(P,sep=.70):
 if not occ:return True
 a=np.array(occ);return not np.any((np.linalg.norm(a[:,:2]-P[:2],axis=1)<sep)&(abs(a[:,2]-P[2])<.7))
# Cluster occupancy using a seeded weighted candidate order. Actual count is
# invented, relative spatial density informed by measured semantic samples.
candidates=np.arange(len(zv));weight=.035+prob[:,0]**1.2;keys=-np.log(np.maximum(rng.random(len(zv)),1e-9))/weight;usedZ=[]
for j in candidates[np.argsort(keys)]:
 if len(usedZ)>=32:break
 z=float(zv[j]+rng.uniform(-.10,.10));x,g,h=seat(z)
 if z<S[0,0]+1.2 or z>S[-1,0]-1.2 or any(abs(z-v)<.78 for v in usedZ):continue
 options=[q for q in D['templates'] if .86<=h/q['seatContactAboveFeetM']<=1.10]
 if not options:continue
 q=options[int(rng.integers(len(options)))];scale=h/q['seatContactAboveFeetM'];loc=np.array([x-.20,-z,g]);yaw=math.pi/2+rng.uniform(-.21,.21)
 if not clear(x+.62*scale,z,.12) or not check(loc,.78):continue
 ob=bpy.data.objects.new(f'crowd CC0 773 optional seated {len(usedZ):03d}',None);ob.instance_type='COLLECTION';ob.instance_collection=cols[q['collection']];bpy.context.collection.objects.link(ob);ob.location=Vector(loc);ob.scale=(scale,scale,scale);ob.rotation_euler.z=yaw;ob.hide_render=False
 rows.append({'kind':'seated','collection':q['collection'],'stationM':z,'scale':scale,'contactErrorM':float(abs(scale*q['seatContactAboveFeetM']-h))});occ.append(loc);usedZ.append(z)
# Existing actual licensed visitor scan templates, use weather-appropriate
# casual poses and vary yaw. no real source people reconstructed/tracked.
scan={}
for o in existing:
 n=o.instance_collection.name
 if 'visitor' in n and 'HSR' in n:scan[n]=o.instance_collection
assert scan
choices=sorted(scan);standing=0
for zone,dx,maxN in [(1,1.2,23),(2,2.5,23)]:
 weight=.025+prob[:,zone]**1.25;order=np.argsort(-np.log(np.maximum(rng.random(len(zv)),1e-9))/weight);added=0
 for j in order:
  if added>=maxN:break
  z=float(zv[j]+rng.uniform(-.20,.20));x,g,h=seat(z);x+=dx+rng.uniform(-.37,.37);loc=np.array([x,-z,g])
  if not clear(x,z) or not check(loc,.83):continue
  n=choices[int(rng.integers(len(choices)))];o=bpy.data.objects.new(f'crowd CC0 773 optional standing {standing:03d}',None);o.instance_type='COLLECTION';o.instance_collection=scan[n];bpy.context.collection.objects.link(o);o.location=Vector(loc);o.rotation_euler.z=float(rng.choice([-math.pi/2,math.pi/2,0,math.pi])+rng.uniform(-.50,.50));o.hide_render=False;scale=float(rng.uniform(.94,1.04));o.scale=(scale,scale,scale)
  occ.append(loc);rows.append({'kind':'standing','stationM':z,'collection':n});standing+=1;added+=1
rep={'newSeatedAvatars':len(usedZ),'newStandingAvatars':standing,'seatedUniqueTemplates':len(set(q['collection'] for q in rows if q['kind']=='seated')),'standingSourceTemplates':len(scan),'maximumEstimatedSeatContactErrorM':max([q.get('contactErrorM',0.) for q in rows],default=0.),'seatingSource':'Microsoft Rocketbox MIT, Copyright (c) 2020 Microsoft','standingSource':'Digital Reality Lab HSRD-100 CC BY 4.0','limits':'Synthetic anonymous positions from relative source semantic occupancy only. No real person tracking, likeness reconstruction, actual count, identity or animation claim. Contact height geometric estimate; visual tests required. Conservative main walking envelope kept clear.'};(p/'central-crowd-769/scene-773-public.json').write_text(json.dumps(rep,indent=2));print('773',rep,flush=True)
