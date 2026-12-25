"""Dusk-only measured roof color on qualified exact triangle; no change to
existing shape, day/night, unsupported south/rear triangles."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'peace-body-1022';rows=[a for a in json.load(open(d/'peace-roof-1043-public.json'))['faces'] if a['faceCoverage']>.6];assert len(rows)==1 and rows[0]['faceIndex']==0
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
src=(p/'apply_north_architecture_580.py').read_text();part=src[src.index('def mathnode'):src.index('# Bank: world texture')].replace('580 day north observed facade toggle','1045 actual dusk roof face')
exec(compile(part,'peace1045_texture','exec'))
o=bpy.data.objects['landmark 177998986 part 3'];o.data=o.data.copy();vals=[]
for a in rows:
 face=o.data.polygons[a['faceIndex']];ma=o.data.materials[face.material_index].copy();ma.name='1045 Peace Hotel actual dusk east roof';o.data.materials.append(ma);face.material_index=len(o.data.materials)-1;O=np.array(a['planeOriginM']);L,H=a['sizeM']
 project_mat(ma,'peace-roof-face',O,np.array(a['axisU'])/L,np.array(a['axisV'])/H,np.array(a['normalWorld']),d/a['texture'],.94,.16)
 vals.extend(q for q in ma.node_tree.nodes if q.name.startswith('1045 actual dusk roof face'))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for q in vals:q.outputs[0].default_value=float(mode=='dusk')
bpy.app.driver_namespace['apply_selected_923']=mode;print('1045 selected candidate roof triangles',len(rows))
