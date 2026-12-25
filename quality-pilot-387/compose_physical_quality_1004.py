"""Composable selected WIP patches after calibrated 959 base + restored mode
hook. 978 Peace rear shape, optional source-native north night 964 and
whole-pane 947, and tested day/dusk pavement 969. Mode-safe wrappers gate
unverified states. Southern spire replacement optional until actual review.
This is an offline physical quality work in progress, not a playable release."""
from pathlib import Path
import bpy,os,json
p=Path.cwd()/'quality-pilot-387'
def run(name):
 print('1004 applying',name,flush=True);exec(compile((p/name).read_text(),name,'exec'),{'__name__':'__main__'})
run('apply_peace_rear_cap_978.py')
run('apply_north_night_native_964.py');run('replace_west_night_windows_947.py');run('apply_selected_night_986.py')
run('apply_paving_delighting_969.py');run('apply_selected_paving_989.py')
if os.environ.get('BUND_SOUTH_SPIRE_994')=='1':
 run('apply_south_finance_985.py');run('replace_south_spire_994.py')
 if os.environ.get('BUND_CROWN_DETAIL_1002')=='1':run('refine_south_crown_detail_1002.py')
 if os.environ.get('BUND_CROWN_LIGHT_996')=='1':run('apply_south_finance_lights_996.py')
if os.environ.get('BUND_CROWD_991')=='1':run('apply_route_crowd_density_991.py')
rep={'selectedBase':'959 precomposed actual checkpoint','enabledCore':['978 rear cap geometry','964 native night','947 whole-pane night','969/989 physically gated day/dusk paving'],'optional':{k:os.environ.get(k,'0') for k in ('BUND_SOUTH_SPIRE_994','BUND_CROWN_DETAIL_1002','BUND_CROWN_LIGHT_996','BUND_CROWD_991')},'limits':'Selected physical WIP candidate patches; individual source/visual proofs available, combined actual regression still required. No final realism or playable claim.'};(p/'composition-1004-public.json').write_text(json.dumps(rep,indent=2));print('1004',rep,flush=True)
