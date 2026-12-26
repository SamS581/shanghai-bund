"""Select validated local day granite as a mode-specific quality branch.
Only call from a new composition after the frozen whole-route comparison.
Current whole-route tests retain their prior baseline. No change to
navigation, other modes, geometry, or prior standalone playable release.
"""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016/active-day-1104/original-granite-1336/actual-1385';R=json.load(open(d/'calibrated-stone-1422-public.json'));assert R['qualifiedBothWholeRGBAndGrain'] and R['actualCalibratedWalkingRenders']==2
exec(compile((p/'apply_measured_rectangular_day_paving_1395.py').read_text(),'validated_local_stone_1395','exec'),{'__name__':'__main__'})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 for k in ('BUND_MEASURED_RECT_PAVING','BUND_MEASURED_RECT_STRIPES','BUND_MEASURED_RECT_ALBEDO'):os.environ[k]=str(int(m=='day'))
 prev(m)
bpy.app.driver_namespace['apply_selected_923']=mode
print('1422 verified local day stone selected (new composition only)',flush=True)
