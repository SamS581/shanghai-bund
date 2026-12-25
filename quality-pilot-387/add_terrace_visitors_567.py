"""Optional anonymous static scan entourage for the actually crowded terrace.
Aggregate person-mask coverage motivates more density; placements are
synthetic, not reconstruction or tracking of individuals in photographs."""
import bpy,json,numpy as np,math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';M=json.load(open(p/'terrace-565-measurements-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);g=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];N,S=M['profiles'];zN=(-.84-N['yIntercept'])/N['ySlope'];zS=(-.84-S['yIntercept'])/S['ySlope'];zNL=(-3.95-N['yIntercept'])/N['ySlope'];zSL=(-3.95-S['yIntercept'])/S['ySlope']
def gy(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def inner(z):return 6.55+.36*np.clip((z+58.6)/(zN+58.6),0,1)
def edge(z):return float(np.interp(z,[zS,zN],[S['meanRailX'],N['meanRailX']]))
floor=bpy.data.objects['565 physical recessed terrace steps and inferred lower landing'];deps=bpy.context.evaluated_depsgraph_get();B=BVHTree.FromObject(floor,deps);rng=np.random.default_rng(567)
old=[o for o in bpy.data.objects if o.name.startswith('crowd CC0') and o.instance_collection and not o.hide_render];templates={}
for o in old:
 k=o.instance_collection.name.split()[-1]
 if k not in templates or 'LOD1' in o.instance_collection.name:templates[k]=o.instance_collection
names=sorted(templates);positions=[np.array(o.location) for o in old];types=[o.instance_collection.name.split()[-1] for o in old];counts={'upper':0,'lower':0};added=[]
def add(x,z,h,kind):
 v=np.array([x,-z,h]);pos=np.array(positions);dist=np.linalg.norm(pos[:,:2]-v[:2],axis=1);same=abs(pos[:,2]-h)<.6
 if np.any((dist<.74)&same):return
 # Avoid choosing a walking template where plausible standing scans exist.
 standing=[k for k in names if k not in ['HSR0015-Body-015','HSR0081-Body-004','HSR0112-Body-044','HSR0161-Body-006']]
 pool=standing if kind=='upper' and len(standing)>=5 else names
 score={k:sum(1/(d+1) for d,t,s in zip(dist,types,same) if s and d<6 and t==k)+rng.uniform(0,.25) for k in pool};k=min(score,key=score.get)
 o=bpy.data.objects.new(f'crowd CC0 terrace optional {kind} {len(added):03d}',None);o.instance_type='COLLECTION';o.instance_collection=templates[k];bpy.context.collection.objects.link(o);o.location=Vector(v)
 # Facing broadly toward the river, rotate away slightly in social groups.
 o.rotation_euler[2]=math.pi/2+rng.uniform(-.48,.48);o.hide_render=False
 positions.append(v);types.append(k);counts[kind]+=1;added.append(o)
for spacing,rowShift in [(0.95,.66),(1.28,1.55)]:
 for z in np.arange(zSL+.7,zNL-.7,spacing):
  zz=float(z+rng.uniform(-.10,.10));x=edge(zz)-rowShift+rng.uniform(-.12,.12);P,normal,idx,dist=B.ray_cast(Vector((x,-zz,2.0)),Vector((0,0,-1.)),10.)
  if P is not None:add(x,zz,float(P.z),'lower')
for z in np.arange(zS+1.15,zN-1.15,.88):
 zz=float(z+rng.uniform(-.10,.10));x=float(inner(zz))-.43-rng.uniform(0,.10)
 # Main walking envelope stays unobstructed even at the tight upper wall.
 if x-.34<float(np.interp(zz,E[:,0],E[:,1]+E[:,3])):continue
 add(x,zz,gy(x,zz),'upper')
rep={'existingVisibleInstances':len(old),'additionalSimulatedInstances':len(added),'regionCounts':counts,'uniqueLicensedTemplates':len(templates),'limits':'Optional anonymous static scan visitors; density target guided by aggregate person mask coverage, no exact real head count/positions. Keep main conservative walk envelope clear; lower terrace access not certified.'};(p/'terrace-crowd-567-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-567-terrace-crowd-candidate.blend'))
