"""Extend physically lit mapped roadway context outside the central
street pilot. Anonymous traffic uses existing licensed CC0 3D templates,
not actual car identities. Lane positions inferred from the mapped
cross-section and visible source street context, not an exact lane survey.
"""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path.cwd()/'quality-pilot-387';d=p/'road-route-812';rows=json.load(open(d/'mapped-812-private.json'));assert all(len(q['intervals'])==1 for q in rows)
L=np.array([[q['station'],*q['intervals'][0]] for q in rows])
segments=[(-201.,-40.),(133.,278.)]
road=bpy.data.objects['mapped road west/east carriageways']
# Use the previously validated central asphalt material when staged;
# do not alter geographic road geometry.
asphalt=bpy.data.materials.get('733 physical asphalt aggregate')
if asphalt is None:
 asphalt=bpy.data.materials.new('821 physical asphalt');asphalt.use_nodes=True;n=asphalt.node_tree.nodes;l=asphalt.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.066,.065,.059,1);bs.inputs['Roughness'].default_value=.82
 g=n.new('ShaderNodeNewGeometry');z=n.new('ShaderNodeTexNoise');z.inputs['Scale'].default_value=66.;z.inputs['Detail'].default_value=2.;l.new(g.outputs['Position'],z.inputs['Vector']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.28;bu.inputs['Distance'].default_value=.011;l.new(z.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],bs.inputs['Normal'])
if asphalt.name not in road.data.materials:road.data.materials.append(asphalt)
mi=road.data.materials.find(asphalt.name);surf=0
for f in road.data.polygons:
 z=-float((road.matrix_world@f.center).y)
 if any(a<=z<=b for a,b in segments):f.material_index=mi;surf+=1
verts=[road.matrix_world@v.co for v in road.data.vertices];tree=BVHTree.FromPolygons(verts,[tuple(q.vertices) for q in road.data.polygons],all_triangles=False)
def roadxyz(z,f):
 a=np.interp(z,L[:,0],L[:,1]);b=np.interp(z,L[:,0],L[:,2]);x=float(a+(b-a)*f);v,no,j,dis=tree.ray_cast(Vector((x,-z,10.)),Vector((0,0,-1)),40.)
 return x,float(v.z if v is not None else np.interp(z,L[:,0],L[:,3]))
# Only replace earlier primitive traffic in the selected outside segments.
hidden=0
for o in bpy.data.objects:
 if o.name.startswith('generic distant traffic') and any(a<=-o.location.y<=b for a,b in segments):o.hide_render=True;hidden+=1
lib=p/'street-vehicles-726/vehicle-templates-730.blend';cols={x.name:x for x in bpy.data.collections if x.name.startswith('730 simulated ')}
if len(cols)<10:
 with bpy.data.libraries.load(str(lib),link=False) as (a,b):b.collections=[x for x in a.collections if x.startswith('730 simulated ')]
 cols={x.name:x for x in b.collections if x}
assert len(cols)>=10
rng=np.random.default_rng(821);placements=[]
def spawn(kind,paint,z,f,direction,stopped=False):
 length={'family-sedan':4.91,'suv':4.66,'city-bus':12.4,'double-deck':12.4}[kind];width={'family-sedan':2.10,'suv':2.14,'city-bus':2.89,'double-deck':2.89}[kind]
 a,b,y=np.interp(z,L[:,0],L[:,1]),np.interp(z,L[:,0],L[:,2]),np.interp(z,L[:,0],L[:,3]);x,y=roadxyz(z,f)
 assert min(x-a,b-x)>width/2+.08
 if any(abs(f-q['roadFraction'])<.075 and abs(z-q['zM'])<(length+q['lengthM'])/2+1. for q in placements):return
 m=cols[f'730 simulated {kind} {paint}'];o=bpy.data.objects.new(f'821 anonymous route traffic {len(placements):03d}',None);o.instance_type='COLLECTION';o.instance_collection=m;bpy.context.collection.objects.link(o);x0,_=roadxyz(z-.5,f);x1,_=roadxyz(z+.5,f);o.location=(x,-z,y+.015);o.rotation_euler.z=math.atan2(x1-x0,1)+(0. if direction>0 else math.pi)
 placements.append({'kind':kind,'asset':m.name,'zM':float(z),'roadFraction':f,'lengthM':length,'widthM':width,'stopped':stopped,'centerWorldM':[x,y,z]})
for a,b in segments:
 for f in [.25,5/12,7/12,.75]:
  z=a+float(rng.uniform(8,15));direction=1 if f<.5 else -1
  while z<b-7:
   k='family-sedan' if rng.random()<.76 else 'suv';spawn(k,int(rng.integers(0,4 if k=='family-sedan' else 3)),z,f,direction)
   z+=float(rng.uniform(20,33))
# Approximate bus/pickup stops in source-observed street areas, no exact
# real bus identity. Keep sufficient mapped curb clearance.
for k,z,f in [('city-bus',-137,.1),('city-bus',-89,.90),('double-deck',-63,.1),('family-sedan',-177,.9),('city-bus',160,.9),('city-bus',204,.1),('suv',241,.9)]:
 spawn(k,0,z,f,1 if f<.5 else -1,True)
# Light pools at the street side estimated from warm public lighting seen
# repeatedly in the dusk source images; no fabricated exact fixture claim.
pool=0
for a,b in segments:
 for j,z in enumerate(np.arange(a+10,b-5,24.)):
  f=.10 if j%2==0 else .90;x,y=roadxyz(z,f)
  la=bpy.data.lights.new('821 inferred street pool '+str(pool),'AREA');la.shape='DISK';la.size=4.0;la.color=(1.,.69,.39);la.energy=0.;la['dusk']=850.;la['night']=1250.;o=bpy.data.objects.new(la.name,la);o.location=(x,-z,y+7.2);bpy.context.collection.objects.link(o);pool+=1
# Restrict new vehicles to separate lower roadway, never pedestrian walk.
en=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);clear=[]
for q in placements:
 x,y,z=q['centerWorldM'];west=np.interp(z,en[:,0],en[:,1]+en[:,2]);clear.append(west-x-q['widthM']/2.)
assert min(clear)>1.
rep={'mappedRoadFacesMaterialReplaced':surf,'additionalAnonymousVehicles':len(placements),'hiddenOldPrimitiveTraffic':hidden,'separateInferredLightPools':pool,'minimumClearanceToMainWalkM':float(min(clear)),'segmentsM':segments,'limits':'Physically grounded generic CC0 vehicle mesh instances on existing mapped lower road, approximate standing and moving lane occupancy based on source road context. No exact real traffic identities/timing/markings or new walking permission.'};(d/'scene-821-public.json').write_text(json.dumps(rep,indent=2));(d/'traffic-821-private.json').write_text(json.dumps(placements,indent=2));print('821',rep,flush=True)
