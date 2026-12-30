"""Cache-only isolated local foundation and mapped roof depth validation.
No building inserted, no scene save/render."""
import bpy,json,numpy as np,runpy
from pathlib import Path
from mathutils import Vector
from collections import Counter
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'mapped-building-local-foundation-private.json').open());F=json.load((P/'mapped-roof-source-facades-private.json').open());rep=D['report'];assert rep['exactTerrainUnionCoverage']>.999 and rep['nativeOverlapM2']<.01
for o in s.objects:
 if o.name.startswith('2004 sixth scenic far skyline supported ribbons'):o.hide_render=True
root=P/'quality-pilot-387';water=runpy.run_path(str(root/'build_signal_original_corridor_source_water_datum_2004.py'))['build'](True);foot=runpy.run_path(str(root/'build_signal_original_corridor_farbank_stone_footing_2004.py'))['build'](True);assert foot['passedSpans']==[1]
# Only the small source footprint-local 15m ground patch, not whole proposed map cover.
name='2004 mapped roof local source foundation CP1324';mesh=bpy.data.meshes.new(name);mesh.from_pydata(D['vertices'],[],D['faces']);mesh.update();assert not mesh.validate(verbose=False,clean_customdata=False) and all(p.normal.z>.80 for p in mesh.polygons)
ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob);old=bpy.data.objects['2004 public-map north scenic terrain'];mesh.materials.append(old.data.materials[0]);bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
def names(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for child in c.children:r.update(names(child,ok))
 return r
vis=names(s.collection)
def first_visible(start,direction,distance):
 start=Vector(start);direction=Vector(direction).normalized();remaining=float(distance);skips=0
 while remaining>1.e-4 and skips<40:
  hit,loc,no,ix,o,M=s.ray_cast(dep,start,direction,distance=remaining)
  if not hit:return None,None,skips
  if not o.hide_render and o.name in vis:return loc,o.name,skips
  dist=(loc-start).length+.05;start=loc+direction*.05;remaining-=dist;skips+=1
 return None,'UNRESOLVED_HIDDEN_OCCLUDERS' if remaining>1.e-4 else None,skips
ground_names={name,'2004 public-map north scenic terrain','mapped far east land actual bank','1656 continuous graded mapped terrain'}
vertical=[];duplicate=[];base=[]
for i,(x,y,z) in enumerate(D['groundSamples']):
 p=Vector((x,y,F['roofZ']+5))
 loc,hit,n=first_visible(p,(0,0,-1),F['roofZ']+5-z+4)
 passed=loc is not None and hit in ground_names and abs(loc.z-z)<.75
 rec=dict(index=i,hitObject=hit,proxyZ=z,actualHitZ=float(loc.z) if loc is not None else None,groundPass=passed,hiddenSkips=n);vertical.append(rec)
 if not passed:duplicate.append(rec)
 if i<len(F['ring']):base.append(float(loc.z-.15) if passed else None)
# No earlier native building overlaps physical footprint; all sampled ground
# points must reach actual inherited/local surface from above fitted roof.
ground_pass=not duplicate and len(base)==len(F['ring'])
rec=dict(localGround=rep,physicalGroundPass=ground_pass,verticalSamples=vertical,verticalConflicts=len(duplicate),actualBottomRingZ=base)
ring=np.array(F['ring']);face=next(q for q in F['faces'] if q['heldPass']);i=face['faceIndex'];a,b=ring[i],ring[(i+1)%len(ring)]
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
rows=[q for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()) if q['row'] in (72,85,95)]
audit=[]
for c in rows:
 O=Vector(B@np.asarray(c['cameraLocalM']));counts=Counter();objcount=Counter();probes=[]
 for u in np.linspace(.05,.95,12):
  xy=a+u*(b-a)
  for h in np.linspace(face['zRangeM'][0]+1,face['zRangeM'][1]-1,6):
   p=Vector((xy[0],xy[1],h));d=p-O;length=d.length;loc,hit,n=first_visible(O,d,length+5)
   if hit=='UNRESOLVED_HIDDEN_OCCLUDERS':kind='unresolved';delta=None
   elif loc is None:kind='missing';delta=None
   else:
    delta=(loc-O).length-length;kind='occluded' if delta<-.7 else 'duplicate' if delta<.7 else 'behind';objcount[hit]+=1
   counts[kind]+=1;probes.append(dict(u=float(u),height=float(h),kind=kind,priorObject=hit,deltaM=delta,hiddenSkips=n))
 total=sum(counts.values());new=(counts['missing']+counts['behind'])/total;dups=counts['duplicate']/total
 passed=new>=.30 and dups<=.10 and counts['unresolved']/total<=.05
 audit.append(dict(row=c['row'],counts=dict(counts),priorObjects=dict(objcount),newFraction=new,duplicateFraction=dups,passDepth=passed,probes=probes))
rec['faceDepthViews']=audit;rec['passDepthAll']=all(r['passDepth'] for r in audit);rec['passPhysicalAndSourceDepth']=ground_pass and rec['passDepthAll'];rec['limits']='Only local source foundation added in ephemeral cache, no new building or broad terrain. Exact actual vertical footprint support and rendered-visible first hits of source-qualified upper wall; source roof/depth shape and hidden sides inferred, no actual render.'
(P/'mapped-building-local-native-audit-private.json').write_text(json.dumps(rec,indent=2))
print('ground pass',ground_pass,'conflicts',len(duplicate),'face depth',[(x['row'],x['newFraction'],x['duplicateFraction'],x['passDepth']) for x in audit],'final',rec['passPhysicalAndSourceDepth'],flush=True)
