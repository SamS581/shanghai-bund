"""Optional effective scene point light scale from actual isolated
physical response + source-only relative illumination profile. Virtual
Blender energy is not measured real fixture wattage. Keep day/night,
positions, colors and light geometry unchanged, idempotent mode reset.
"""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'route-native-joints-1399/dusk-material-light-fit-1440/response-1459';D=json.load(open(d/'lamp-response-1459-public.json'));assert D['qualifiedPhysicalResponseCandidate'];scale=float(D['candidateGlobalEffectiveMultiplier']);assert .5<=scale<=32.;Q=json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows'];rows=[]
for q in Q:
 o=bpy.data.objects.get(q['light'])
 if not o or o.type!='LIGHT':continue
 if o.data.users>1:o.data=o.data.copy()
 rows.append((o,np.array(q['lightPosition'])))
assert len(rows)>=38;prev=bpy.app.driver_namespace['apply_selected_923'];state={}
def mode(m):
 prev(m)
 for o,pos in rows:
  old=state.get(o.name)
  if old and abs(float(o.data.energy)-old[1])<1e-4:o.data.energy=old[0]
 state.clear()
 if m!='dusk' or os.getenv('BUND_EFFECTIVE_LAMP_1460','0')!='1':return
 total=0.;changed=0
 for o,pos in rows:
  if np.linalg.norm(np.asarray(o.matrix_world.translation)-pos)>.40:continue
  base=float(o.data.energy);total+=base;o.data.energy=base*scale;state[o.name]=(base,float(o.data.energy));changed+=1
 assert changed>=34;rep={'changedVirtualLights':changed,'effectiveMultiplier':scale,'priorTotalSceneEnergyW':total,'newTotalSceneEnergyW':sum(v[1]for v in state.values()),'limits':'Calibrated effective virtual scene light scale, not measured real fixture power. Independent actual scene comparison required; no day/night or position change.'};(d/'scene-1460-public.json').write_text(json.dumps(rep,indent=2));print('1460 actual scene effective lamp trial',rep,flush=True)
bpy.app.driver_namespace['apply_selected_923']=mode
