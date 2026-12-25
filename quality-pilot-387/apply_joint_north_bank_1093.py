"""Dusk-only joint surveyed/height-supported northern structural candidate.
Preserve originals, object IDs and existing physical material so actual
comparison identifies geometry benefit before replacing appearance."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/joint-bank-1091';G=json.load(open(p/'geometry-1091-private.json'));rows=[]
for k,q in G.items():
 o=bpy.data.objects[q['object']];assert o.type=='MESH';o.data=o.data.copy();me=o.data;old=np.array([v.co[:] for v in me.vertices],'f4');W=np.array(q['V']);assert len(W)==len(old),(o.name,len(W),len(old));new=np.array([o.matrix_world.inverted()@Vector(a) for a in W[:,[0,2,1]]*[1,-1,1]],dtype='f4');rows.append((o,old,new))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);on=mode=='dusk'
 for o,old,new in rows:o.data.vertices.foreach_set('co',(new if on else old).ravel());o.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1093-public.json').write_text(json.dumps({'updatedObjects':[o.name for o,_,_ in rows],'mode':'dusk only','limits':'Frozen joint corrected envelope. Existing texture projection still registered to old geometry and may lose coverage. Actual compare required.'},indent=2));print('1093 joint structure',len(rows),flush=True)
