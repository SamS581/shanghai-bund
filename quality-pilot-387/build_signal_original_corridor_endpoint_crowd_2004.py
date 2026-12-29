"""Optional scenic continuation of the aggregate anonymous population beyond
walkable target. No route extension, no inferred actual identities/positions.
Only the source-supported first 17.48m of context receives fictional people;
farther inferred deck stays empty. Original CC0 linked meshes reused.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-endpoint-context-refined-deck-private.json'));G=json.load(open(R/'original-corridor-remaining-anonymous-layout-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));start=ss[0];end=min(ss[-1],start+D['sourceSupportedAlongExtentM']);assert end-start>12
 reference=[q for q in G['placements']if start-20<=q['station']<start];assert len(reference)>20
 density=len(reference)/20.;count=min(65,int(round(density*(end-start))));rng=np.random.default_rng(1253)
 # Existing objects contain exactly the anonymous CC0 mesh variants (and
 # optionally already assigned fictional wardrobe overrides). Copy only
 # these meshes and instance materials, not any source capture identity.
 prior=[o for o in bpy.context.scene.objects if o.name.startswith(('2004 optional anonymous CC0 visitor','2004 optional source-released scan visitor'))];assert len(prior)>20;scanned=prior[0].name.startswith('2004 optional source-released scan visitor');assert all(o.name.startswith('2004 optional source-released scan visitor')==scanned for o in prior);prefix='2004 optional source-released scan visitor' if scanned else '2004 optional anonymous CC0 visitor'
 coll=bpy.data.collections.new('2004 optional endpoint scenic fictional visitors');bpy.context.scene.collection.children.link(coll);bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();s=bpy.context.scene;used=[];attempts=0;rejected=0;feet=[]
 # Empirical lateral-zone fraction and scale, random independent station and
 # orientation. No reconstruction of individual real visitors or tracks.
 fractions=np.array([q['fraction']for q in reference]);scales=np.array([q['scale']for q in reference]);yaw=np.array([q['yaw']for q in reference]);existing=np.array([list(o.location)[:2]for o in prior]);
 for attempts in range(count*10):
  if len(used)>=count:break
  st=float(rng.uniform(start+.8,end-.5));k=int(rng.integers(len(reference)));fr=float(np.clip(fractions[k]+rng.normal(0,.025),.08,.92));i=int(np.clip(np.searchsorted(ss,st)-1,0,len(ss)-2));a=(st-ss[i])/(ss[i+1]-ss[i]);j=min(29,int(fr*30));b=fr*30-j;P=(1-a)*((1-b)*V[i,j]+b*V[i,j+1])+a*((1-b)*V[i+1,j]+b*V[i+1,j+1]);
  if len(existing) and np.linalg.norm(existing-P[:2],axis=1).min()<.85:continue
  if used and np.linalg.norm(np.asarray(used)[:,:2]-P[:2],axis=1).min()<.72:continue
  hit,l,n,ix,o,M=s.ray_cast(dep,Vector(P)+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2)
  if not hit or o.name!='2004 nonwalkable endpoint context continuation paving' or abs(l.z-P[2])>.08:rejected+=1;continue
  proto=prior[int(rng.integers(len(prior)))];mesh=proto.data;ob=bpy.data.objects.new(f'{prefix} endpoint {len(used):03d}',mesh);coll.objects.link(ob)
  if scanned:ob['source']=proto['source'];ob['sourcePose']=proto['sourcePose'];ob['license']=proto['license']
  for a0,b0 in zip(ob.material_slots,proto.material_slots):
   if b0.link=='OBJECT':a0.link='OBJECT';a0.material=b0.material
  z=np.asarray([v[2]for v in proto.bound_box]);height=float(z.max()-z.min());target=float(np.clip((height*proto.scale.x)*rng.uniform(.93,1.07),1.42,1.93));factor=target/height;ob.scale=(factor,)*3;ob.location=l+Vector((0,0,-float(z.min())*factor));ob.rotation_euler.z=float(yaw[k]+rng.normal(0,.36));used.append(list(l));feet.append(abs(ob.location.z+z.min()*factor-l.z))
 bpy.context.view_layer.update();return dict(scenicLengthM=end-start,referenceBandM=20.,priorAggregateCount=len(reference),approximateCrowdPerM=density,candidateCount=count,placed=len(used),rejectedGround=rejected,footResidualMaxM=max(feet,default=0),prototypeMeshes=len({o.data.name for o in prior}),assetSource='HSRD-100 by Digital Reality Lab, CC BY 4.0' if scanned else 'Original CC0 visitor prototypes',limits='Optional static source-released adult photogrammetry scans placed fictionally on source-supported scenic endpoint. No actual historical presence, identity, movements, surveyed occupancy or route extension.' if scanned else 'Fictional static CC0 visitors on the source-supported visual endpoint continuation only, beyond the navigable route. Aggregate density extrapolation, no actual source individuals, poses, movements or surveyed occupancy; no route extension.')
