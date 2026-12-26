"""Select previously actual-validated interim lowered head and neutral stone
for day only, with runtime state checks. Further refined frame/stone details
remain separate candidates. Never label source-derived head as exact survey."""
import bpy,json,hashlib,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320';d=p/'actual-1323';R=json.load(open(d/'evaluation-1323-public.json'));rows=R['rows'];assert len(rows)==2
for q in rows:
 for reg in ['head','pier']:assert q['regions'][reg]['MAE']['lowered']<q['regions'][reg]['MAE']['base'],q
for k in ['walk-north-base','walk-north-lowered','walk-side-lowered']:assert (d/(k+'-oidn.png')).is_file()
prev=bpy.app.driver_namespace['apply_selected_923'];ob=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('lamp pole','luminous lamp shade','1322 source profile lantern','493 stone cap','493 lamp anchored inferred pier','493 measured pier','measured granite pier','inferred pier cap'))]
def snap(m,enabled):
 os.environ['BUND_LANTERN_SHAPE']='lowered' if enabled else 'off';os.environ['BUND_PIER_DAY_NEUTRAL']='1' if enabled else '0';prev(m);g={};v={};ma={}
 for o in ob:
  if o.name.startswith('lamp pole'):g[o.name]=hashlib.sha256(np.array([list(q.co) for q in o.data.vertices],dtype='f4').tobytes()).hexdigest()
  v[o.name]=(bool(o.hide_render),tuple(round(float(x),6) for x in o.location))
  if o.name.startswith(('493 ','measured granite pier','inferred pier cap')):ma[o.name]=tuple(q.material_index for q in o.data.polygons)
 return g,v,ma
checks=[]
for m in ['day','dusk','night']:
 a,b,c=snap(m,False);A,B,C=snap(m,True)
 # New candidate locations can be assigned by callback even when hidden;
 # visible object state ignores hidden-only positional values.
 vv=sum(a0[0]!=B[k][0] or ((not a0[0]) and a0[1]!=B[k][1]) for k,a0 in b.items())
 row={'mode':m,'poleMeshesChanged':sum(a[k]!=A[k] for k in a),'visibleStateChanged':vv,'stoneMaterialIndexChangedObjects':sum(c[k]!=C[k] for k in c)};checks.append(row)
 if m=='day':assert all(row[k]>0 for k in ['poleMeshesChanged','visibleStateChanged','stoneMaterialIndexChangedObjects']),row
 else:assert row['poleMeshesChanged']==row['visibleStateChanged']==row['stoneMaterialIndexChangedObjects']==0,row
def selected(m):
 os.environ['BUND_LANTERN_SHAPE']='lowered' if m=='day' else 'off';os.environ['BUND_PIER_DAY_NEUTRAL']='1' if m=='day' else '0';prev(m)
bpy.app.driver_namespace['apply_selected_923']=selected;selected('day')
(d/'selected-1335-public.json').write_text(json.dumps({'selection':'interim actual-validated lowered source-profile lamp and neutral stone in day mode','modeChecks':checks,'sourceImprovementPct':[{n:100*(1-q['regions'][n]['MAE']['lowered']/q['regions'][n]['MAE']['base']) for n in ['head','pier']} for q in rows],'limits':'Actual source and walking-eye checks completed; approximate physical mesh not exact. This state audit does not rerender night/dusk; newer refined frame/panel/cap candidates are separate.'},indent=2));print('1335 selected interim foreground day',checks,flush=True)
