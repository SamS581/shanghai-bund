"""Keep corrected south spire/anchored lighting as optional night-only WIP.
The candidate failed the dusk whole-photo test at the second position, so
preserve existing day and dusk geometry exactly. No object deletion."""
import bpy,json
from pathlib import Path
old=bpy.data.objects['solid south spire measured crown 474']
new=[o for o in bpy.data.objects if o.get('985 candidate') or o.name.startswith('996 inferred lower body wash')]
assert len(new)>15
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 night=mode=='night'
 old.hide_render=night;old.hide_viewport=night
 for o in new:o.hide_render=not night;o.hide_viewport=not night
bpy.app.driver_namespace['apply_selected_923']=mode
p=Path.cwd()/'quality-pilot-387';rep={'oldObject':old.name,'candidateObjects':len(new),'enabledMode':'night','limits':'Historical light reference, not measured current night scene. Night visual WIP only; non-night frame equivalence still required.'};(p/'spire-night-1030-public.json').write_text(json.dumps(rep));print(rep,flush=True)
