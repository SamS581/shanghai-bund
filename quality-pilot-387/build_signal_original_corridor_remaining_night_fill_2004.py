"""Experimental night-time promenade illumination: retain source-anchored
lantern geometry and add softly distributed inferred city-side spill.
No absolute night photometry recovered; compare actual same-eye renders
against prior before selecting. Existing day/dusk/world/sky unchanged."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(gain=3.5,fill=160.,local_only=False):
 assert 1.0<=gain<=8.0 and 0<=fill<=800.
 E=json.load(open(R/'original-corridor-lamp-pool-evidence-private.json'));assert E['qualifiedLamps']>=2
 D=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));centerline=V[:,15,:2]
 chosen=[];excluded=0
 lightObjects={ob.data.name:ob for ob in bpy.context.scene.objects if ob.type=='LIGHT'}
 for ld in bpy.data.lights:
  if ld.name.startswith('2004 ') and 'tracked dusk lantern' in ld.name.lower() and ld.energy>0:
   if local_only:
    ob=lightObjects.get(ld.name)
    if ob is None or np.linalg.norm(centerline-np.asarray(ob.matrix_world.translation)[:2],axis=1).min()>13.:excluded+=1;continue
   old=float(ld.energy);ld.energy=min(175. if gain<=5. else 360.,old*gain);chosen.append((old,float(ld.energy)))
 # Diffuse inferred area fill from urban surroundings, not actual added
 # visible fixtures or a claim of measured source positions. Place only
 # landward, above measured/inferred deck, and aim at promenade.
 out=[]
 for ss0 in (448.,464.,480.,496.,507.):
  i=int(np.argmin(abs(ss-ss0)));c=V[i,15].copy();land=V[i,-1].copy();side=land-c;side[2]=0.;side/=np.linalg.norm(side);loc=land+side*2.8+np.array([0.,0.,5.8]);target=c+np.array([0.,0.,.20])
  ld=bpy.data.lights.new('2004 inferred night urban spill area','AREA');ld.energy=fill;ld.color=(1.,.79,.58);ld.shape='RECTANGLE';ld.size=12.;ld.size_y=8.;ob=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(ob);ob.location=Vector(loc);ob.rotation_euler=Vector(target-loc).to_track_quat('-Z','Y').to_euler();out.append(ss0)
 bpy.context.view_layer.update()
 return dict(trackedLightsAdjusted=len(chosen),trackedLightsOutsideLocalScope=excluded,localOnly=local_only,originalMedianEnergy=float(np.median([q[0]for q in chosen]))if chosen else None,trialMedianEnergy=float(np.median([q[1]for q in chosen]))if chosen else None,inferredSoftFillAreas=len(out),approximateFillEnergy=fill,sourceEvidenceLamps=E['qualifiedLamps'],sourceRelativeDuskLum=E['medianMeasuredRatio'],limits='Visual night illumination hypothesis: source-anchored existing lantern positions and inferred urban spill; no measured night intensity or precise luminaire photometry. Night sky and distant building materials unchanged.')
