"""Cache-only native visible overlap/visibility gate, no save or render.
Uses CP1293 exact poses and CP1303 conditional water; no later overlay meshes,
so visible area is an upper bound until actual fully integrated comparison.
"""
from pathlib import Path
import bpy,math,json,numpy as np
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view
from collections import Counter
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load((P/'north-ground-source-candidate-corrected-private.json').open())
assert D["report"]["old_bank_transform_max_m"]<1e-5
V=np.array(D["vertices"],float) # CP1319: already north-positive native Y
F=D['faces'];Q=np.array([V[f].mean(axis=0) for f in F])
s=bpy.context.scene;c=s.camera;assert 'integrated-static-cache' in bpy.data.filepath
W=json.load((R/'original-corridor-middle-integrated-farbank-footing-audit-private.json').open())['layers']['sourceWaterDatum']
for o in s.objects:
 if o.name.startswith('2004 sixth scenic far skyline supported ribbons'):o.hide_render=True
for rec in W['waterObjects']:
 o=bpy.data.objects[rec['name']]
 p=np.array([(o.matrix_world@v.co).z for v in o.data.vertices])
 assert abs(np.median(p)-rec['priorZ'])<1.e-4
 M=o.matrix_world.copy();M.translation.z+=W['changeM'];o.matrix_world=M
bpy.context.view_layer.update()
dep=bpy.context.evaluated_depsgraph_get()
def visible_collection_ids(coll,ancestors_visible=True):
 ok=ancestors_visible and not coll.hide_render
 names={o.name for o in coll.objects if ok}
 for child in coll.children:names.update(visible_collection_ids(child,ok))
 return names
render_objects=visible_collection_ids(s.collection)
def visible(o):
 return o is not None and not o.hide_render and o.name in render_objects
def first_visible(start,direction,distance):
 start=Vector(start);direction=Vector(direction).normalized();remaining=float(distance);skips=0
 while remaining>1.e-4 and skips<40:
  hit,loc,n,ix,o,M=s.ray_cast(dep,start,direction,distance=remaining)
  if not hit:return None,None,skips
  if visible(o):return loc,o.name,skips
  travel=(loc-start).length+.05;start=loc+direction*.05;remaining-=travel;skips+=1
 if remaining>1e-4:return None,'UNRESOLVED_HIDDEN_OCCLUDERS',skips
 return None,None,skips
# Candidate duplicate audit sampled independently of camera via fixed deterministic index stride.
sample=np.linspace(0,len(F)-1,320,dtype=int);overlaps=[];counts=Counter();hidden=0
for i in sample:
 p=Vector(Q[i]);loc,name,n=first_visible(p+Vector((0,0,2.5)),(0,0,-1),9.5);hidden+=n
 if name:
  counts[name]+=1
  if loc is not None and abs(loc.z-p.z)<=2.5 and 'water' not in name.lower() and 'river' not in name.lower():
   overlaps.append(dict(face=int(i),name=name,deltaZ=float(loc.z-p.z)))
# Same exact eye heights/station indices as CP1293; no fake source pose.
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=27
views=[]
def assess(reg,i,heading,eye_height=None,ground_deviation=None):
 uv=np.array([tuple(world_to_camera_view(s,c,Vector(p))) for p in V])
 valid=[];area=[]
 for j,f in enumerate(F):
  a=uv[f]
  if np.min(a[:,0])>1 or np.max(a[:,0])<0 or np.min(a[:,1])>1 or np.max(a[:,1])<0 or np.any(a[:,2]<=0):continue
  aa=abs(float(np.sum(a[:,0]*np.roll(a[:,1],-1)-np.roll(a[:,0],-1)*a[:,1])))*.5*s.render.resolution_x*s.render.resolution_y
  if aa<.02:continue
  valid.append(j);area.append(aa)
 idx=np.linspace(0,len(valid)-1,min(180,len(valid)),dtype=int) if valid else []
 visible_area=0; blocked=Counter();missing=0;uncertain=0;evidence=[]
 for it in idx:
  k=valid[it]; target=Vector(Q[k]);d=target-c.location;distance=d.length
  loc,name,n=first_visible(c.location,d,distance-.07)
  if name is None:missing+=1;visible_area+=area[it];evidence.append(int(k))
  elif name=='UNRESOLVED_HIDDEN_OCCLUDERS':uncertain+=1
  else:blocked[name]+=1
 views.append(dict(region=reg,row=i,heading=heading,eyeHeightM=eye_height,groundRayDeviationM=ground_deviation,projectedCandidateFaces=len(valid),projectedUnoccludedUpperBoundPixels=float(sum(area)),sampledFaces=len(idx),sampledNoNearerVisibleSurface=missing,sampledVisibleProjectedAreaPixels=visible_area,sampledUnresolvedHidden=uncertain,blockerNames=dict(blocked),sampledVisibleFaceIDs=evidence))
 print(reg,i,heading,len(valid),len(idx),missing,'area',visible_area,flush=True)
for reg,i,heading in [('fourth',10,'along'),('fourth',45,'river'),('third',160,'heritage')]:
 Wd=np.asarray(json.load((R/f'original-corridor-{reg}-refined-deck-private.json').open())['vertices']).reshape(-1,31,3)
 p=Vector(Wd[i,15]);loc,name,n=first_visible(p+Vector((0,0,2.1)),(0,0,-1),4.2)
 assert name==f'2004 {reg} corridor corridor refined upper promenade paving' and abs(loc.z-p.z)<.06,(reg,name,loc)
 c.location=loc+Vector((0,0,1.65));t=Vector(Wd[min(i+4,len(Wd)-1),15]-Wd[max(i-4,0),15]);t.z=0;t.normalize();out=Vector(Wd[i,0]-Wd[i,15]);out.z=0;out.normalize()
 h={'along':t+out*.27,'river':out,'heritage':-out}[heading];h.z=-.10;h.normalize();c.rotation_euler=h.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 assess(reg,i,heading,1.65,float(abs((c.location.z-1.65)-p.z)))
# CP1269/CP1302 frozen whole-photo validation camera geometry, not heldout color fit.
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s.render.resolution_x=880;s.render.resolution_y=560
for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()):
 if q['row'] not in (72,85,95):continue
 assert q['part']=='holdout'
 M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
 bpy.context.view_layer.update();assess('reserved-photo',q['row'],'pudong')
rec=dict(priorNativeCP1271Cache=True,CP1303WaterDatumApplied=W['conditionalDatumM'],CP1293MatchedEyeStations=True,additionalCP1293LayersAbsent=True,nativeTransform='(x,y,z), CP1319 corrected from legacy south-positive ring',sampledGroundFaces=len(sample),sampledNativeSameHeightOverlaps=len(overlaps),sampledOverlapRecords=overlaps,sampledGroundRayHits=dict(counts),hiddenSkipped=hidden,views=views,limits='Rendered-visibility-filtered first hit, temporary CP1303 water and hide rejected old ribbons. Native CP1271 cache does not include later CP1293 selected overlays, so apparent visible area is an upper bound; face centroid sampling not full raster, possible crop edges remain. No candidate geometry added, no scene edit or actual render.')
(P/'north-ground-native-corrected-visibility-audit-private.json').write_text(json.dumps(rec,indent=2));print('Native ground overlap',len(overlaps),'of',len(sample),flush=True)
