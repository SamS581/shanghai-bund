"""Simulated anonymous visitors seated on the measured stair profile and
standing on the inferred terrace. Licensed generic posed characters;
no captured person's likeness, individual placement, or identity copied.
"""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-plaza-817';q=json.load(open(d/'tracks-818-private.json'));P=np.array([r['worldM'] for r in q[:3]]);O=P[0,[0,2]];E=P[-1,[0,2]]-O;E/=np.linalg.norm(E);N=np.array([-E[1],E[0]]);pitch=np.linalg.norm(P[-1,[0,2]]-O)/4;rise=(P[0,1]-P[-1,1])/4;first=-pitch;deck=P[0,1]+1.5*rise;bottom=deck-7*rise
root=p/'assets/rocketbox-769';T=json.load(open(root/'templates-771-public.json'))['templates'];wanted=[q['collection'] for q in T]
cols={c.name:c for c in bpy.data.collections if c.name in wanted}
if len(cols)<len(wanted):
 with bpy.data.libraries.load(str(root/'seated-templates-771.blend'),link=False) as (a,b):b.collections=wanted
 cols={c.name:c for c in b.collections if c}
assert len(cols)==len(wanted)
scan={}
for o in bpy.data.objects:
 if o.name.startswith('crowd CC0') and o.instance_collection and 'HSR' in o.instance_collection.name:scan[o.instance_collection.name]=o.instance_collection
# Diverse standing body scans use existing licensed templates.
assert scan
rng=np.random.default_rng(822);R=[];occ=[];env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
def xyz(a,b,y):
 x,z=O+E*a+N*b;return np.array([float(x),float(-z),float(y)])
def clear(loc,extent):
 x,z=loc[0],-loc[1]
 if not env[0,0]<=z<=env[-1,0]:return True
 return x+extent < np.interp(z,env[:,0],env[:,1]+env[:,2])-.13
def sep(loc,minD):
 return not occ or min(np.linalg.norm(q[:2]-loc[:2]) for q in occ)>minD
def instantiate(name,c,loc,yaw,scale):
 o=bpy.data.objects.new(name,None);o.instance_type='COLLECTION';o.instance_collection=c;bpy.context.collection.objects.link(o);o.location=Vector(loc);o.rotation_euler.z=yaw;o.scale=(scale,scale,scale);return o
# Dense seated groups along the top two benches of the observed broad
# steps; 3 rises approximately match a generic seated pose. Variation in
# positions and clothing remains simulated rather than identifying people.
for row,count in [(0,10),(3,5)]:
 a=first+row*pitch-.14;y=deck-row*rise;feet=y-3*rise
 ns=np.linspace(-6.9,6.1,count)+rng.uniform(-.18,.18,count)
 for b in ns:
  loc=xyz(a,b,feet);opts=[q for q in T if .84<=3*rise/q['seatContactAboveFeetM']<=1.08]
  if not opts or not clear(loc,.75) or not sep(loc,.80):continue
  q=opts[int(rng.integers(len(opts)))];sc=3*rise/q['seatContactAboveFeetM'];yaw=math.atan2(E[0],E[1])+rng.uniform(-.18,.18)
  instantiate('crowd CC0 822 north stair seated '+str(len(R)),cols[q['collection']],loc,yaw,sc);occ.append(loc);R.append({'kind':'seated','row':row,'locationBlenderM':loc.tolist(),'template':q['collection'],'verticalContactErrorM':float(abs(sc*q['seatContactAboveFeetM']-3*rise))})
# Standing groups and open space across deck; not in stairs or walkway.
for i in range(22):
 a=float(rng.uniform(-20.,-2.));b=float(rng.uniform(-6.6,5.9));loc=xyz(a,b,deck)
 if not clear(loc,.45) or not sep(loc,.93):continue
 name=sorted(scan)[int(rng.integers(len(scan)))];s=float(rng.uniform(.94,1.06));instantiate('crowd CC0 822 north terrace standing '+str(len(R)),scan[name],loc,float(rng.uniform(-math.pi,math.pi)),s);occ.append(loc);R.append({'kind':'standing','locationBlenderM':loc.tolist(),'template':name})
rep={'anonymousSeated':sum(q['kind']=='seated' for q in R),'anonymousStanding':sum(q['kind']=='standing' for q in R),'sourceTemplateCount':len(set(q['template'] for q in R)),'maxEstimatedSeatContactErrorM':max([q.get('verticalContactErrorM',0) for q in R],default=0),'licenses':'Microsoft Rocketbox MIT generic seated animation stills and HSRD CC BY 4.0 generic standing scans','limits':'Source-visible relative occupation of steps inspired anonymous simulated density; actual individual identities, positions and behavior not reconstructed. Walking envelope kept clear; visual foot/seat contact test required.'};(d/'crowd-822-public.json').write_text(json.dumps(rep,indent=2));(d/'crowd-822-private.json').write_text(json.dumps(R,indent=2));print('822',rep,flush=True)
