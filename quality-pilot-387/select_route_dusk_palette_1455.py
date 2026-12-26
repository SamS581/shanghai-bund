"""Choose the independently actual-validated dusk physical paving branch
for the next integrated WIP, not a global override of frozen benchmark
compositions. Day/night explicitly retain the preceding renderer. New
grain and lamp options only after separate repeated tests and a combined
actual validation, not assumed improvements by composition."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';R=p/'route-native-joints-1399';q=json.load(open(R/'actual-1437/evaluation-1437-public.json'));rows=[r for r in q['rows']if not r['walkingEye']];assert len(rows)==4 and all(r['bestCandidateRGBReductionPct']>0 for r in rows) and any(r['walkingEye'] for r in q['rows'])
# These helpers are installed only in the new integrated composition;
# preserve frozen comparison scene used by previous render scripts.
os.environ['BUND_ROUTE_TEST_CALIBRATED']='1';os.environ['BUND_ROUTE_WIDE_MATERIAL']='1';os.environ['BUND_ROUTE_DUSK_PALETTE']='1'
for name in ('apply_route_measured_paving_1414.py','apply_route_dusk_palette_1437.py'):exec(compile((p/name).read_text(),name,'exec'),{'__name__':'__main__'})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 os.environ['BUND_ROUTE_PAVING_VARIANT']='calibrated' if m=='dusk' else 'off';os.environ['BUND_ROUTE_PAVING_MODES']='dusk';os.environ['BUND_ROUTE_DUSK_PALETTE']='1' if m=='dusk' else '0';prev(m)
bpy.app.driver_namespace['apply_selected_923']=mode
# Inspect actual material switch and palette state across repeated cycle.
test=[]
for m in ('day','dusk','night','day','dusk'):
 mode(m);sw=[n.outputs[0].default_value for ma in bpy.data.materials if ma.use_nodes and ma.name.startswith('physically tiled paving tile-') for n in ma.node_tree.nodes if n.name=='1407 route measured material switch'];assert len(sw)>=12 and all(v==float(m=='dusk')for v in sw),(m,sw);test.append({'mode':m,'activeMaterialBranches':int(sum(sw)),'possibleMaterialBranches':len(sw)})
mode('day')
rep={'actualIndependentDuskReserves':len(rows),'newDuskGroundMaskReductionPct':[r['bestCandidateRGBReductionPct']for r in rows],'modeSwitchChecks':test,'limits':'Actual independently validated dusk-only physical paving branch, no day/night material changes. Combined crowd-inclusive and actual other-mode regression required before delivery. Frozen benchmark composition unchanged.'};(R/'selected-dusk-paving-1455-public.json').write_text(json.dumps(rep,indent=2));print('1455 selected dusk physical WIP switch',test,flush=True)
