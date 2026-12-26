"""Frozen street-derived north context object 25 roof/footprint. Dusk
experimental variant only, other modes preserve previous geometry.
Existing material and visibility fallback preserved; no source image
or texture from independent street reserve used."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/white-panels-1199';q=json.load(open(p/'street-roof-1218-private.json'))['25'];o=bpy.data.objects[q['object']];assert o.type=='MESH';o.data=o.data.copy();old=np.asarray([v.co[:] for v in o.data.vertices],'f4');W=np.asarray(q['V']);assert len(old)==len(W),(len(old),len(W));new=np.asarray([o.matrix_world.inverted()@Vector(a) for a in W[:,[0,2,1]]*[1,-1,1]],'f4')
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 o.data.vertices.foreach_set('co',(new if m=='dusk' else old).ravel());o.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'street-roof-1223-scene-public.json').write_text(json.dumps({'object':q['object'],'modifiedVertices':len(old),'mode':'experimental dusk only','limits':'Street-derived frozen roof/offset, original materials and existing projector preserved; actual independent views required.'},indent=2));print('1223 street-derived north candidate',o.name,flush=True)
