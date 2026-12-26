"""Reversible static visitor activity/near LOD experiment. Retain the
existing anonymous placements, floor contacts, crowd size, seated and
lower street figures. Assign actual licensed casual scan poses only to
compatible standing/walking positions; no reconstruction of real people.
"""
import bpy,json,math,re,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'assets/hsrd-1438';T=json.load(open(d/'template-1443-public.json'));A={q['poseId']:q for q in json.load(open(d/'wardrobe-orientation-1444-public.json'))['rows']};D=json.load(open(p/'crowd-wardrobe-1439/wardrobe-1439-public.json'));W=np.load(p/'wide-edge-crowd-1180/wide-occupancy-1180-private.npz');Z=W['Z'];U=W['U'];L=W['L']
originals=[q for q in T['templates'] if q['lod']=='lod2' and q.get('variant','original')=='original'];pairs={q['poseId'] for q in T['pairedLODValidation']};near={q['poseId']:q for q in T['templates'] if q['lod']=='lod1' and q.get('variant','original')=='original' and q['poseId'] in pairs};wanted=[q['collection'] for q in originals+list(near.values())]
with bpy.data.libraries.load(str(d/'activity-templates-1443-private.blend'),link=False) as (a,b):
 assert all(n in a.collections for n in wanted);b.collections=wanted
classes=D['classes'];target=np.array([D['regions'][q]['fitCameraBalancedFraction'] for q in ('upper','lower')]);total=np.zeros_like(target);rng=np.random.default_rng(1446)
old=[o for o in bpy.data.objects if o.instance_collection and o.name.startswith(('crowd CC0','HSRD visitor','scanned visitor','HSRD LOD1 visitor','1181 anonymous standing')) and not any(k in o.name.lower() for k in ('seated','sitting','lower street'))];old.sort(key=lambda o:o.name);assert len(old)>100,len(old)
places=np.array([list(o.matrix_world.translation) for o in old]);xy=places[:,:2];z=-places[:,1];rows=[];mapping={};subjects={};rejected={}
def subject(name):
 m=re.search(r'HSR\d{4}',name);return m.group() if m else None
orig_ids=[subject(o.instance_collection.name) for o in old];assigned=orig_ids.copy();scale=np.array([max(abs(v) for v in o.scale) for o in old]);seq=rng.permutation(len(old))
for i in seq:
 o=old[i];x=float(places[i,0]);st=float(z[i]);dist=np.linalg.norm(xy-xy[i],axis=1);valid_height=abs(places[:,2]-places[i,2])<1.3;nn=np.where(valid_height&(dist>1e-4))[0];closest=float(min(dist[nn],default=10.));rel_e=float(np.interp(st,Z,U))-x;rel_w=x-float(np.interp(st,Z,L));walking='walk' in o.name.lower();edge=rel_e<2.4 and rel_e>.4;isolated=closest>1.25
 if walking:activities={'walking'}
 elif edge and isolated:activities={'standing','photographing','phone'}
 else:activities={'standing','phone','drink'} | ({'gesture'} if isolated else set())
 # Distinct capture subjects within 5 m, even if different poses.
 local={assigned[j] for j in nn if dist[j]<5};eligible=[]
 for q in originals:
  id=q['poseId'];a=A[id];dim=np.array(q['originalDimensionsM']);radius=float(np.linalg.norm(dim[:2])*.5*scale[i]);
  if q['activity'] not in activities or not a['tentativeForwardQualified'] or subject(id) in local:continue
  if closest<radius+.44 or min(rel_e,rel_w)<radius+.14:continue
  # Prefer a modest, source-informed wardrobe prior, not direct image matching.
  col=np.array([a['clothingRegionClasses'][k]['classAreaFractions'] for k in ('upper','lower')]);score=float(np.square((total+col)/(len(rows)+1)-target).sum());score+=.018*float(rng.random())
  if edge and q['activity']=='photographing':score-=.030
  if walking and q['activity']=='walking':score-=.010
  eligible.append((score,q,col,radius))
 if not eligible:rejected['noCompatibleSubjectPoseClearance']=rejected.get('noCompatibleSubjectPoseClearance',0)+1;continue
 _,q,col,radius=min(eligible,key=lambda v:v[0]);id=q['poseId'];forward=np.array(A[id]['feetDirectionLocalXY']);angle=math.atan2(forward[1],forward[0]);oldyaw=float(o.rotation_euler.z)
 # Direction hypothesis from source shoe geometry; preserve old longitudinal
 # orientation for walking, face east toward river for camera poses at edge.
 # Render comparison is required before selecting this candidate.
 targetyaw=(0.0+float(rng.uniform(-.23,.23))) if edge and q['activity']=='photographing' else (math.pi/2 if math.sin(oldyaw)>=0 else -math.pi/2) if walking else oldyaw
 orig=o.instance_collection;o.instance_collection=bpy.data.collections[q['collection']];o.rotation_euler.z=targetyaw-angle;assigned[i]=subject(id);total+=col;mapping[o.name]=(orig,o.instance_collection,bpy.data.collections[near[id]['collection']] if id in near else None,oldyaw,float(o.rotation_euler.z));rows.append({'poseId':id,'activity':q['activity'],'pairedLOD':id in near,'minimumNeighborDistanceM':closest,'sourceBodyRadiusM':radius,'sourceOrientationTentative':True,'priorTemplate':orig.name})
report={'unchangedPopulation':len(old),'reassigned':len(rows),'newDistinctPoses':len({q['poseId'] for q in rows}),'pairedLODAvailableInstances':sum(q['pairedLOD'] for q in rows),'activityCounts':{k:sum(q['activity']==k for q in rows) for k in sorted({q['activity']for q in rows})},'estimatedSourceRegionFractions':(total/max(len(rows),1)).tolist(),'rejections':rejected,'limits':'Optional static synthetic crowd trial. Same existing anonymous floor placement and scale, approximate activity orientation from footwear, local subject repetition and conservative body radius clearance. Not actual captured people, animations, or verified physical collision-free crowd. Original textures only until separate clothing derivative visual review.'};(d/'activity-1446-scene-public.json').write_text(json.dumps(report,indent=2));print('1446 optional activity',report,flush=True)
def activity_lod_1446(camera,enabled=True):
 count=0
 for name,(orig,lo,hi,y0,y1) in mapping.items():
  o=bpy.data.objects[name];isNear=bool(enabled and hi and (o.matrix_world.translation-camera).length<8.0);o.instance_collection=(hi if isNear else lo) if enabled else orig;o.rotation_euler.z=y1 if enabled else y0;count+=int(isNear)
 return count
bpy.app.driver_namespace['activity_lod_1446']=activity_lod_1446
