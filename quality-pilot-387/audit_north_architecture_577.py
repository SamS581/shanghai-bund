"""Inspect exact existing object bounds and vertices for Bank of China and
Peace Hotel upper structures; no alteration."""
import bpy,json,numpy as np
from pathlib import Path
out=Path.cwd()/'quality-pilot-387/north-landmarks-575'
ids=['177995050','177998982','177998986']
d=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not any(('landmark '+q) in o.name or ('solid building '+q) in o.name for q in ids):continue
 V=np.array([o.matrix_world@v.co for v in o.data.vertices]);W=V[:,[0,2,1]].copy();W[:,2]*=-1
 d.append({'name':o.name,'hidden':o.hide_render,'pass':o.pass_index,'boundsMin':W.min(0).tolist(),'boundsMax':W.max(0).tolist(),'vertices':len(W),'meshSample':W.tolist() if len(W)<250 else [],'materials':[m.name if m else '' for m in o.data.materials]})
(out/'existing-geometry-577-private.json').write_text(json.dumps(d,indent=2))
for r in d:print(r['name'],r['hidden'],[round(x,2) for x in r['boundsMin']],[round(x,2) for x in r['boundsMax']],r['vertices'],r['materials'],flush=True)
