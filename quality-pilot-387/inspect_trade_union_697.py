"""Inventory the old trade-union solid and any matching detailed assets."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'trade-union-front-689';rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or ('178405872' not in o.name and '178407318' not in o.name):continue
 V=[o.matrix_world@v.co for v in o.data.vertices]
 if not V:continue
 rows.append({'name':o.name,'hidden':o.hide_render,'replaced':bool(o.get('bund_replaced_by_physical',False)),'minXYZ':[min(v[i] for v in V) for i in range(3)],'maxXYZ':[max(v[i] for v in V) for i in range(3)],'materials':[{'name':ma.name,'images':[q.image.name for q in ma.node_tree.nodes if q.type=='TEX_IMAGE' and q.image]} for ma in o.data.materials if ma and ma.use_nodes]})
(d/'existing-scene-697-private.json').write_text(json.dumps(rows,indent=2));print([q for q in rows if '178405872' in q['name']],flush=True)
