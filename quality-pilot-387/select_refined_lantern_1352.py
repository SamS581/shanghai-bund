"""Select the actual-validated refined day lantern, physical access seam
and neutral pier sides as one combination. Runtime state regression
checks day-only geometry/material assignment, including dusk/night after
day has exercised the callbacks. No exact fixture survey claim."""
import bpy,os,json,hashlib,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320';d=p/'actual-1331';r=json.load(open(d/'evaluation-1331-public.json'));assert len(r['rows'])==2
for q in r['rows']:
 for reg in ('head','pier'):assert q['regions'][reg]['MAE']['refined']<q['regions'][reg]['MAE']['lowered']<q['regions'][reg]['MAE']['base']
for k in ('held-00','held-03','walk-north','walk-side'):assert (d/(k+'-refined-oidn.png')).is_file()
prev=bpy.app.driver_namespace['apply_selected_923'];obs=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('lamp pole','luminous lamp shade','1337 ','493 stone cap','493 lamp anchored inferred pier','493 measured pier','measured granite pier','inferred pier cap'))]
def request(m,enabled):
 v=enabled and m=='day';os.environ['BUND_LANTERN_SHAPE']='lowered' if v else 'off'
 for key in ('BUND_PIER_DAY_NEUTRAL','BUND_PIER_PANEL','BUND_PIER_SIDE_NEUTRAL'):os.environ[key]='1' if v else '0'
 prev(m)
def snap(m,enabled):
 request(m,enabled);a={};b={};c={}
 for o in obs:
  if o.name.startswith('lamp pole'):a[o.name]=hashlib.sha256(np.array([list(v.co) for v in o.data.vertices],dtype='f4').tobytes()).hexdigest()
  b[o.name]=(bool(o.hide_render),tuple(round(float(x),6) for x in o.location))
  if o.name.startswith(('493 ','measured granite pier','inferred pier cap')):c[o.name]=tuple(x.material_index for x in o.data.polygons)
 return a,b,c
base={m:snap(m,False) for m in ('day','dusk','night')};rows=[]
for m in ('day','dusk','night'):
 # Explicit day enabled before the non-day test detects leaked panel slots.
 if m!='day':request('day',True)
 a,b,c=base[m];A,B,C=snap(m,True);v=sum(x[0]!=B[k][0] or ((not x[0]) and x[1]!=B[k][1]) for k,x in b.items())
 z={'mode':m,'poleMeshesChanged':sum(a[k]!=A[k] for k in a),'visibleStateChanged':v,'stoneMaterialObjectsChanged':sum(c[k]!=C[k] for k in c)};rows.append(z)
 if m=='day':assert all(z[k]>0 for k in ('poleMeshesChanged','visibleStateChanged','stoneMaterialObjectsChanged')),z
 else:assert all(z[k]==0 for k in ('poleMeshesChanged','visibleStateChanged','stoneMaterialObjectsChanged')),z
def selected(m):request(m,True)
bpy.app.driver_namespace['apply_selected_923']=selected;selected('day')
(d/'selection-1352-public.json').write_text(json.dumps({'modeChecks':rows,'selectedImprovementPct':[{k:100*(1-q['regions'][k]['MAE']['refined']/q['regions'][k]['MAE']['base']) for k in ('head','pier')} for q in r['rows']],'limits':'Actual independently validated daytime close scene, state-level non-day restoration, no rerendered night/dusk or exact fixture survey claim.'},indent=2));print('1352 selected refined day fixtures',rows,flush=True)
