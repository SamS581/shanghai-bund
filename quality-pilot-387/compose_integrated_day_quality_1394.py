"""Integrated selected DAY physical work-in-progress. Use only existing
actual-validated mode-gated day corrections and sky if full actual test
passes. Pending paving/canopy trials excluded until visual review."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
def run(name):
 print('1394 applying',name,flush=True);exec(compile((p/name).read_text(),name,'exec'),{'__name__':'__main__'})
core=['compose_physical_quality_1051.py','apply_joint_north_bank_1093.py','apply_joint_day_only_1316.py','apply_corrected_day_projection_1316.py','select_north_day_1327.py','apply_native_day_cloud_sky_1326.py','select_native_day_cloud_1347.py','apply_day_lantern_refined_1337.py','apply_pier_access_panel_1329.py','apply_pier_side_neutral_1330.py','select_refined_lantern_1352.py']
for name in core:run(name)
os.environ['BUND_SKIP_FINANCE_GEOMETRY']='1'
for name in ('apply_south_day_native_split_1373.py','select_south_day_bund_1374.py','apply_day_local_vendor_state_1371.py','select_day_local_vendor_1376.py'):
 run(name);core.append(name)
s=p/'north-context-1016/active-day-1104/extended-native-sky-1375/actual-1379/evaluation-1379-public.json'
if s.exists():
 H={q['case']:q for q in json.load(open(s))['rows']}
 if set(H)=={'held-south','held-00','held-03','walk-south','walk-north'} and all(H[k]['reductionPct']>0 for k in ('held-south','held-00','held-03')):
  for name in ('apply_extended_day_sky_1378.py','select_extended_day_sky_1393.py'):run(name);core.append(name)
(p/'integrated-day-1394-public.json').write_text(json.dumps({'selectedHooks':core,'excludedPending':['1385/1390 rectangular paving','1387 canopy geometry','1392 candidate albedo','1345 rejected foliage chroma','985 duplicate finance geometry'],'limits':'Integrated actual-selected individual day improvements, full translated real render validation still required. No playable delivery or lifelike quality claim.'},indent=2));print('1394 integrated day physical hooks',len(core),flush=True)
