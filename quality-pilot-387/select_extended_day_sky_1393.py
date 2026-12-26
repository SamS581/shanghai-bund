"""Promote camera-visible extended DAY sky only after actual three-reserve
and two walking-height renderer checks. Audit exact image binding and
mode-specific physical-world nodes with option on/off. No GI or water
alteration, no claim of complete cloud-time reconstruction."""
import bpy,os,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/extended-native-sky-1375';r=json.load(open(p/'actual-1379/evaluation-1379-public.json'));H={q['case']:q for q in r['rows']};assert set(H)=={'held-south','held-00','held-03','walk-south','walk-north'} and all(q['actual'] for q in H.values())
assert all(H[k]['reductionPct']>0 for k in ('held-south','held-00','held-03')) and all(H[k]['walkingEye'] for k in ('walk-south','walk-north'))
D=p/'actual-1379'
for k in H:
 for v in ('base','extended'):assert (D/(k+'-'+v+'-oidn.png')).exists()
prev=bpy.app.driver_namespace['apply_selected_923'];nodes=bpy.context.scene.world.node_tree.nodes;env=nodes['1326 observed native day cloud detail']
def snap(m,on):
 os.environ['BUND_EXTENDED_DAY_SKY']='1' if on else '0';prev(m)
 # Exact persistent node state; exclude only the candidate camera sky
 # image. Other image bindings and strength factors remain identical.
 images={q.name:q.image.name if q.image else None for q in nodes if q.type in ('TEX_ENVIRONMENT','TEX_IMAGE') and q!=env}
 vals={q.name:float(q.inputs['Strength'].default_value) for q in nodes if q.type=='BACKGROUND' and not q.inputs['Strength'].is_linked}
 return env.image.name,images,vals
rows=[]
for m in ('day','dusk','night'):
 a,A,b=snap(m,False)
 if m!='day':snap('day',True)
 c,C,d=snap(m,True);assert A==C and b==d,m;assert (a!=c)==(m=='day'),m;rows.append({'mode':m,'changedCameraSkyBinding':a!=c,'otherWorldImageBindingsChanged':sum(A[k]!=C[k] for k in A),'worldStrengthValuesChanged':sum(b[k]!=d[k] for k in b)})
def mode(m):
 os.environ['BUND_EXTENDED_DAY_SKY']='1' if m=='day' else '0';prev(m)
bpy.app.driver_namespace['apply_selected_923']=mode;mode('day')
(p/'selected-1393-public.json').write_text(json.dumps({'modeChecks':rows,'actualSkyErrorReductionPct':{k:H[k]['reductionPct'] for k in ('held-south','held-00','held-03')},'limits':'Actual extended camera-visible daytime sky validated at three geometry-registered appearance reserves and two translated eyes. State-level other-mode check, not full scene rerender equivalence. No physical sky illumination or reflected water changed.'},indent=2));print('1393 selected extended actual camera sky',rows,flush=True)
