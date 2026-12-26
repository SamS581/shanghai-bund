"""Select the independently verified world-aligned day sky appearance only.
Runtime checks mode switch and camera-only routing. No lighting, reflection
or non-camera sky claim. Existing day lighting remains unchanged."""
import os,bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'native-cloud-1326-actual';r=json.load(open(d/'evaluation-1326-public.json'));q=[x for x in r['rows'] if not x['walkingEye']];w=[x for x in r['rows'] if x['walkingEye']]
assert len(q)==2 and len(w)==2 and all(x['relativeImprovementPct']>0 for x in q)
n=bpy.context.scene.world.node_tree.nodes;mix=n['1326 camera sky detail only'];cam=n['Camera sky radiance'];assert len(mix.outputs[0].links)==1 and mix.outputs[0].links[0].to_node==cam
prev=bpy.app.driver_namespace['apply_selected_923']
def selected(mode):
 os.environ['BUND_CLOUD_DETAIL']='1' if mode=='day' else '0';prev(mode)
checks=[]
for mode in ('day','dusk','night'):
 selected(mode);v=float(mix.inputs[0].default_value);assert v==float(mode=='day'),(mode,v);checks.append({'mode':mode,'newCameraSkyMix':v})
bpy.app.driver_namespace['apply_selected_923']=selected;selected('day')
(d/'selection-1347-public.json').write_text(json.dumps({'selectedReserveSkyImprovementPct':[x['relativeImprovementPct'] for x in q],'cameraOnlyLinkVerified':True,'modeChecks':checks,'limits':'Runtime switch check; camera-only world cloud appearance. Physical global illumination and water reflection stay previous sky; no exact simultaneous cloud or night change claim.'},indent=2));print('1347 selected validated sky',checks,flush=True)
