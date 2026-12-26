"""Only select the local dated DAY activity correction after actual reserve
and walking comparison pass. Check exact original vendor visibility by
mode after exercising DAY toggle. No permanent object deletion."""
import bpy,os,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/day-activity-1370';v=json.load(open(p/'actual-1371/evaluation-1371-public.json'));r=next(r for r in v['rows'] if r['case']=='held-02');assert r['relativeImprovementPct']>0 and any(z['case']=='walk-south' and z['actual'] for z in v['rows'])
D=json.load(open(p/'scene-1371-public.json'));O=[bpy.data.objects[n] for n in D['names']];prev=bpy.app.driver_namespace['apply_selected_923']
def state(m,on):
 os.environ['BUND_DAY_LOCAL_VENDOR_OFF']='1' if on else '0';prev(m);return [o.hide_render for o in O]
rows=[]
for m in ('day','dusk','night'):
 a=state(m,False)
 if m!='day':state('day',True)
 b=state(m,True);diff=sum(x!=y for x,y in zip(a,b));rows.append({'mode':m,'changedRenderVisibility':diff})
 if m=='day':assert diff>0 and all(b),rows
 else:assert diff==0,rows
def mode(m):
 os.environ['BUND_DAY_LOCAL_VENDOR_OFF']='1' if m=='day' else '0';prev(m)
bpy.app.driver_namespace['apply_selected_923']=mode;mode('day')
(p/'selected-1376-public.json').write_text(json.dumps({'actualSourceRegionImprovementPct':r['relativeImprovementPct'],'modeStateChecks':rows,'limits':'Mode-state selection of temporary dated local vendor visibility only, actual source benchmark and walking view. No geometry deletion, no claim of correct activity at all times.'},indent=2));print('1376 selected day-only local temporary visibility',rows,flush=True)
