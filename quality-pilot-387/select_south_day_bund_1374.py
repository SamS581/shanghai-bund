"""Prepare selected Bund Center body-only source-native day candidate
after actual reserve improvement, keep finance geometry and native texture
off because actual gain was negligible. Explicit runtime state audit,
actual matched/translated validation of isolated combination still required."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363';q=json.load(open(p/'actual-1365/evaluation-1365-public.json'));r=next(z for z in q['rows'] if z['case']=='held-02');assert r['bund']['relativeImprovementPct']>5 and r['finance']['relativeImprovementPct']<2
base=bpy.app.driver_namespace['apply_selected_923'];N=[n for m in bpy.data.materials if m.use_nodes for n in m.node_tree.nodes if n.name.startswith('1373 native south ')];assert any('bund' in n.name for n in N)
def mode(m):
 os.environ['BUND_SOUTH_DAY_NATIVE']='0';os.environ['BUND_SOUTH_DAY_BUND']='1' if m=='day' else '0';os.environ['BUND_SOUTH_DAY_FINANCE']='0';base(m)
checks=[]
for m in ('day','dusk','night'):
 mode(m);a=[n.outputs[0].default_value for n in N if 'bund' in n.name];b=[n.outputs[0].default_value for n in N if 'finance' in n.name];assert all(x==float(m=='day') for x in a) and all(x==0 for x in b),m;checks.append({'mode':m,'bundEnabled':sum(a),'financeEnabled':sum(b)})
mode('day');bpy.app.driver_namespace['apply_selected_923']=mode
(p/'bund-only-mode-1374-public.json').write_text(json.dumps({'combinedNativeReserveImprovementPct':r['bund']['relativeImprovementPct'],'modeChecks':checks,'limits':'Body-only runtime shader state. Actual combined comparison supports local Bund improvement, finance rejected; isolated integrated comparison still required.'},indent=2));print('1374 selective day tower',checks,flush=True)
