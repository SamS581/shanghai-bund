"""Trial physically brighter existing four source-located local promenade
lamps. Preserve source fixture position/orientation, sky and other lights.
Modeled energy multiplier based on broad real night photo pavement luma,
not calibrated real lamp power. No emissive ground or global exposure."""
import bpy,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;D=json.loads((R/'northern-night-light-inventory-private.json').read_text());names=[x['object']for x in D['near'] if x['type']=='AREA'];assert len(names)==4,names;changed=[]
for name in names:
 o=bpy.data.objects[name];d=o.data;before=float(d.energy);d.energy=before*3.;changed.append({'object':name,'priorModeledEnergy':before,'trialModeledEnergy':float(d.energy),'positionUnchanged':True,'orientationUnchanged':True})
(R/'northern-night-lamp-3x-public.json').write_text(json.dumps({'limits':'Threefold modeled lamp energy calibration hypothesis; actual source photos have unknown exposure, modeled Blender W not measured hardware power. Physical lights only, no exposure or sky change.','changes':changed},indent=2));print(changed,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-night-upper-deck-lamp3x-2004-trial.blend'),compress=False)
