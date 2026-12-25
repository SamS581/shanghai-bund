"""Densify measured northern canopy using actual 3D leaf twig templates
already in selected scene and conservative training-only supported centers.
No billboards, no inferred whole trees. Do not change old geometry."""
import bpy,json,numpy as np,math
from mathutils import Vector,Euler
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';q=p/'north-canopy-587';D=np.load(q/'dense-canopy-candidates-private.npz');P=D['positions'];support=D['support'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
templates=[]
for i in range(3):
 name='measured foliage twig template 482 '+str(i);co=bpy.data.collections.get(name)
 if co is None:continue
 ext=[]
 for obj in co.objects:
  if obj.type=='MESH':
   V=np.array([obj.matrix_world@Vector(v) for v in obj.bound_box]);ext.append(V)
 if ext:
  V=np.concatenate(ext,axis=0);extent=V.max(0)-V.min(0);templates.append((co,extent))
assert templates,'existing 3D botanical twig templates missing'
rng=np.random.default_rng(588)
# Favor breadth across source-supported cells, but keep a bounded geometry
# increment. Need verify actual render memory and silhouette.
# Spatial stratification: random ordering of true supported cells, no new positions.
indices=rng.permutation(len(P))[:2200];selected=[]
for i in indices:
 x,y,z=P[i]
 if x>np.interp(z,E[:,0],E[:,1])-4.2 or y<1.8:continue
 j=int(rng.integers(len(templates)));co,ext=templates[j];o=bpy.data.objects.new(f'588 dense measured north foliage {i:05d}',None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=co
 o.location=(float(x),-float(z),float(y));w=float(rng.uniform(1.0,1.25));s=w/max(ext[0],ext[1]);o.scale=(s,s,s);o.rotation_euler=Euler((float(rng.uniform(-.25,.25)),float(rng.uniform(-.25,.25)),float(rng.uniform(0,2*math.pi))),'XYZ');selected.append(i)
r={'newClusters':len(selected),'sourceCandidates':len(P),'medianIndependentCameraSupport':float(np.median(support[selected])),'templateCount':len(templates),'sizeWidthM':[1.,1.25],'limits':'Measured centers, CC0 botanical branch analogue, additional volume approximate. Actual held-out image silhouette, geometry and memory checks required.'};(q/'scene-report-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-588-north-canopy-candidate.blend'))
