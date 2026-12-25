"""Dusk-only real native east body texture, bounded to the exact physical
wall plane; no geometry, night or day change."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'peace-body-1022';a=json.load(open(d/'peace-east-body-1026-public.json'))
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
src=(p/'apply_north_architecture_580.py').read_text();part=src[src.index('def mathnode'):src.index('# Bank: world texture')].replace('580 day north observed facade toggle','1027 native east body dusk')
exec(compile(part,'peace1027_texture','exec'))
T=np.array(a['axisWorld']);N=np.array(a['normalWorld']);u0,u1=a['uBoundsM'];v0,v1=a['vBoundsM'];O=np.array(a['planeOriginM'])+T*u0+[0,v0,0]
vals=[]
for i in [0,1]:
 o=bpy.data.objects[f'landmark 177998986 part {i}']
 for j,ma in enumerate(o.data.materials):
  if not ma or not ma.use_nodes:continue
  mat=ma.copy();mat.name=f'1027 Peace native front body {i}-{j}';o.data.materials[j]=mat
  project_mat(mat,'peace-east-body',O,T/(u1-u0),np.array([0,1/(v1-v0),0]),N,d/'peace-east-body-1026-rgba.png',.93,.26)
  vals.extend(q for q in mat.node_tree.nodes if q.name.startswith('1027 native east body dusk'))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for q in vals:q.outputs[0].default_value=float(mode=='dusk')
bpy.app.driver_namespace['apply_selected_923']=mode
print('1027 Peace dark native front wall materials',len(vals),flush=True)
