"""Source-fitted spatial dusk lamp intensity candidate, after independent
TRAIN-camera material-separated radiance qualification. Keep actual
luminaire positions, existing physical light types, color, total
energy and day/night mode unchanged. Relative weights are bounded and
mean-normalized, not actual measured lamp wattage; actual independent
whole-photo rendered evaluation required.
"""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'route-native-joints-1399/dusk-material-light-fit-1440';D=json.load(open(d/'dusk-light-fit-1440-public.json'));W=json.load(open(d/'relative-lamp-weights-1440-private.json'));assert D['qualifiedIndividualSourceFit']
# Physical point-only prior is closest to actual existing lamp type.
# Require independent isotropic improvement too; do not change lamp
# direction merely because the combined source proxy fit scored well.
cand=next(q for q in W['models'] if q['individualLampWeights'] and q['directionalFraction']==0.);shared=next(q for q in W['models'] if not q['individualLampWeights'] and q['directionalFraction']==0.)
assert cand['reserve']['meanReductionPct']>5 and cand['reserve']['meanReductionPct']>shared['reserve']['meanReductionPct']+2
L=json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows'];weights=np.asarray(cand['relativeWeights']);assert len(weights)==len(L);raw=np.clip(weights/max(weights.mean(),1e-7),0,3.);scale=.50+.50*raw;scale/=scale.mean();rows=[];mismatch=[]
for q,w in zip(L,scale):
 ob=bpy.data.objects.get(q['light'])
 if not ob or ob.type!='LIGHT':mismatch.append({'light':q['light'],'reason':'missing actual light'});continue
 # Mode changes to daytime fixtures happen separately; physical dusk
 # branch should still align to source fitted position. Test on mode call.
 if ob.data.users>1:ob.data=ob.data.copy()
 rows.append((ob,np.asarray(q['lightPosition']),float(w)))
assert len(rows)>=38,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923'];last={}
def mode(m):
 prev(m)
 # The mode hook may be called twice; do not compound candidate scaling.
 for ob,_,_ in rows:
  old=last.get(ob.name)
  if old and abs(float(ob.data.energy)-old[1])<1e-4:ob.data.energy=old[0]
 last.clear()
 if m!='dusk' or os.getenv('BUND_DUSK_SPATIAL_LAMPS','0')!='1':return
 valid=[];skipped=[]
 for ob,pos,w in rows:
  err=float(np.linalg.norm(np.asarray(ob.matrix_world.translation)-pos))
  if err>.40:skipped.append({'name':ob.name,'positionResidualM':err});continue
  valid.append((ob,float(ob.data.energy),w))
 assert len(valid)>=34,len(valid)
 denom=sum(e*w for ob,e,w in valid);base=sum(e for _,e,_ in valid);norm=base/max(denom,1e-8)
 for ob,e,w in valid:ob.data.energy=e*w*norm;last[ob.name]=(e,float(ob.data.energy))
 rep={'changedActualLampCount':len(valid),'priorTotalEnergyW':base,'candidateTotalEnergyW':sum(float(ob.data.energy) for ob,_,_ in valid),'minimumMultiplier':min(w*norm for _,_,w in valid),'maximumMultiplier':max(w*norm for _,_,w in valid),'sourceIndependentReserveReductionPct':cand['reserve']['meanReductionPct'],'sourceSharedReductionPct':shared['reserve']['meanReductionPct'],'unchangedPositionMismatchCount':len(skipped),'limits':'Mode-safe actual physical light energy redistribution, capped relative coefficients. Not measured wattage, lamp position or beam shape change, day/night unaffected. Actual ground light appearance pending.'};assert abs(rep['candidateTotalEnergyW']-base)<.02*max(1,base);(d/'scene-1442-public.json').write_text(json.dumps(rep,indent=2));print('1442 actual dusk lamp energy redistribution',rep,flush=True)
bpy.app.driver_namespace['apply_selected_923']=mode
