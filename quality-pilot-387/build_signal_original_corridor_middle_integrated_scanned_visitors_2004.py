"""Optional bounded region crowd of original clothed CC0 anonymous visitor
prototypes. Fixed fictional positions from aggregated training-only density.
Mesh instances share geometry/materials; no source persons or trajectories."""
import bpy,numpy as np,json,os
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(center,width=80,scanned=True):
 assert scanned and 0<width<=90
 D=json.load(open(R/'original-corridor-remaining-anonymous-layout-private.json'));extended=scanned and os.environ.get('BUND_SCAN_EXTENDED')=='1';file=Path.cwd()/'restore/human-assets'/('hsrd100_lod2_extended_visitor_prototypes.blend' if extended else 'hsrd100_lod2_visitor_prototypes.blend' if scanned else 'anonymous_cc0_visitor_prototypes.blend');assert file.exists();prefix='2004 CC-BY scan visitor' if scanned else '2004 CC0 original anonymous visitor';instancePrefix='2004 optional source-released scan visitor' if scanned else '2004 optional anonymous CC0 visitor'
 full_route=scanned and os.environ.get('BUND_SCAN_FULL_ROUTE')=='1'
 if full_route:
  early=json.load(open(R/'original-corridor-early-anonymous-layout-private.json'));D['placements']=early['placements']+D['placements']
 namesDeck={'first':'2004 original corridor refined upper promenade paving','second':'2004 next corridor corridor refined upper promenade paving',**{r:f'2004 {r} corridor corridor refined upper promenade paving' for r in ('third','fourth','fifth','sixth')}};regions=('third','fourth');assert full_route and extended
 with bpy.data.libraries.load(str(file),link=False) as (src,dst):
  dst.objects=[x for x in src.objects if x.startswith(prefix)]
 P=[o for o in dst.objects if o and o.type=='MESH'];assert len(P)>=4
 group=bpy.data.collections.new('2004 optional licensed scanned visitors' if scanned else '2004 optional original CC0 visitors');s=bpy.context.scene;s.collection.children.link(group);bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();checked=placed=skipped=0;feet=[];names=set();usedScans=[];rng=np.random.default_rng(1265)
 for i,q in enumerate(D['placements']):
  if abs(q['station']-center)>width/2:continue
  checked+=1;p=Vector(q['world']);hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2)
  if not hit or o.name not in {namesDeck[reg]for reg in regions} or abs(l.z-p.z)>.10:skipped+=1;continue
  if scanned and extended:
   nearby={subject for loc,subject in usedScans if np.linalg.norm(np.asarray(loc)[:2]-np.asarray(l)[:2])<3.0};choices=[a for a in P if str(a['sourcePose']).split('-Body-')[0] not in nearby] or P;proto=choices[int(rng.integers(len(choices)))];usedScans.append((list(l),str(proto['sourcePose']).split('-Body-')[0]))
  else:proto=P[(i*7+q['prototypeIndex'])%len(P)] if scanned else P[q['prototypeIndex']%len(P)]
  mesh=proto.data;ob=bpy.data.objects.new(f'{instancePrefix} {i:03d}',mesh);group.objects.link(ob)
  if scanned:ob['source']=proto['source'];ob['sourcePose']=proto['sourcePose'];ob['license']=proto['license']
  z=np.array([v[2] for v in proto.bound_box]);height=float(z.max()-z.min());assert 1.2<height<2.2
  target=(height if scanned else [1.68,1.60,1.74,1.57,1.76,1.63][q['prototypeIndex']%len(P)])*q['scale'];factor=target/height;ob.scale=(factor,)*3;ob.location=l+Vector((0,0,-float(z.min())*factor));ob.rotation_euler.z=q['yaw'];feet.append(abs(ob.location.z+z.min()*factor-l.z));names.add(proto.name);placed+=1
 bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
 # Additional center-lane sample audit, separate from entire static width
 # because fictional people intentionally occupy noncentral ground.
 total=clear=0;blocked=[]
 for reg in regions:
  g=json.load(open(R/('original-corridor-refined-deck-private.json' if reg=='first' else 'original-corridor-next-refined-deck-private.json' if reg=='second' else f'original-corridor-{reg}-refined-deck-private.json')));v=np.array(g['vertices']).reshape(-1,31,3);ss=np.linspace(g['stationStart'],g['stationEnd'],len(v))
  for j,st in enumerate(ss):
   if j%5 or abs(st-center)>width/2:continue
   p=Vector(v[j,15])+Vector((0,0,1.65));d=Vector(v[min(j+3,len(v)-1),15]-v[max(0,j-3),15]);d.z=0;d.normalize();total+=1;h,l,n,ix,o,M=s.ray_cast(dep,p,d,distance=min(1.5,max(.01,ss[-1]-st)) if reg=='sixth' else 1.5)
   if not h:clear+=1
   else:blocked.append(o.name)
 assert total>0 and total==clear and not blocked;return dict(candidateBand=checked,placed=placed,rejectedGround=skipped,prototypeCount=len(names),fullRouteSourceLayout=full_route,scopedRegions=list(regions),extendedPoseLibrary=extended,nearbyDuplicateSubjectAvoidance=extended,linkedMeshes=True,footResidualMaxM=max(feet,default=0),centerForwardSamples=total,centerForwardClear=clear,blocked=blocked,assetSource='HSRD-100 by Digital Reality Lab, CC BY 4.0, https://huggingface.co/datasets/digitalrealitylab/HSRD-100' if scanned else 'Original CC0 visitor prototypes',limits='Optional static source-released clothed adult photogrammetry scans, fictional aggregate placement. No claim these individuals visited Shanghai; no person identification, animation, or runtime streaming validation.' if scanned else 'Optional static original CC0 clothed visitors, approximate aggregate density, fixed fictional positions, bounded preview band. Not real people, pose capture, animated crowd, or validated runtime streaming.')
