"""Same previously calibrated northern joint envelopes as dusk, but optionally
apply only in DAY. The current combined walk omitted the earlier corrected
day geometry and projected foreground fragments onto distant buildings.
Restore exact old positions otherwise, leave night untouched."""
import bpy,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/joint-bank-1091';G=json.load(open(p/'geometry-1091-private.json'));rows=[]
for q in G.values():
 o=bpy.data.objects[q['object']];assert o.type=='MESH';W=np.asarray(q['V']);assert len(W)==len(o.data.vertices)
 new=np.array([o.matrix_world.inverted()@Vector(a) for a in W[:,[0,2,1]]*[1,-1,1]],dtype='f4');rows.append((o,new))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 if m=='day' and os.getenv('BUND_DAY_NORTH_CLEAN','0')=='1':
  for o,new in rows:o.data.vertices.foreach_set('co',new.ravel());o.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1316-day-geometry-public.json').write_text(json.dumps({'objects':len(rows),'mode':'day only candidate; preserves previous dusk and night callback','limits':'Corrected geometry from 1091 source/mapped envelopes, exact existing mesh topology. Requires corrected source graph 1316 and current actual render selection.'},indent=2));print('1316 optional day geometry',len(rows),flush=True)
