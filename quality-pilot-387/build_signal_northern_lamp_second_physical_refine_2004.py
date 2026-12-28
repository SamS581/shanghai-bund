"""Second bounded local night-light appearance hypothesis. The source photo
training pavement is both brighter and warmer than the current preview.
Retain exact four calibrated lamp positions/aim, no global exposure edit."""
import bpy,sys,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-night-light-inventory-private.json').read_text());names=[d['object']for d in D['near']if d['type']=='AREA'];assert len(names)==4;rows=[]
for name in names:
 o=bpy.data.objects[name];d=o.data;before=float(d.energy);old=tuple(d.color);assert abs(before-540)<.01
 d.energy=before*1.35;d.color=(1.,.84,.64);rows.append({'beforeModeledEnergy':before,'candidateModeledEnergy':float(d.energy),'beforeColor':old,'candidateColor':list(d.color),'positionAndAimUnchanged':True})
rep={'trials':rows,'limits':'Four existing source-located local promenade lamps only. Modeled energy/color hypothesis based on broad source0/2 pavement appearance and local reserve5. Unknown real fixture photometry and source exposure; no global sky/exposure edit.'}
(R/'northern-night-lamp-second-refine-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-night-northern-lamp-second-2004-trial.blend'),compress=False)
