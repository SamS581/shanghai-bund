"""Optional dusk-only near-corner south wall. Exact face assignment, bounded
source plane and alpha; no source stretched onto far side or roof."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'peace-body-1022';a=json.load(open(d/'peace-south-body-1035-public.json'))
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
src=(p/'apply_north_architecture_580.py').read_text();part=src[src.index('def mathnode'):src.index('# Bank: world texture')].replace('580 day north observed facade toggle','1036 native south body dusk')
exec(compile(part,'peace1036_texture','exec'))
T=np.array(a['axisWorld']);N=np.array(a['normalWorld']);u0,u1=a['uBoundsM'];v0,v1=a['vBoundsM'];O=np.array(a['planeOriginM'])+T*u0+[0,v0,0]
o=bpy.data.objects['solid building 177998986'];o.data=o.data.copy();face=o.data.polygons[4];ma=o.data.materials[face.material_index].copy();ma.name='1036 Peace native close south side';o.data.materials.append(ma);face.material_index=len(o.data.materials)-1;project_mat(ma,'peace-south-body',O,T/(u1-u0),np.array([0,1/(v1-v0),0]),N,d/'peace-south-body-1035-rgba.png',.88,.4)
vals=[q for q in ma.node_tree.nodes if q.name.startswith('1036 native south body dusk')]
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for q in vals:q.outputs[0].default_value=float(mode=='dusk')
bpy.app.driver_namespace['apply_selected_923']=mode
print('1036 Peace south close face',len(vals),flush=True)
