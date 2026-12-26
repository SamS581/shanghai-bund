import bpy,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'/'quality-pilot-959-composed-WIP.blend'
with bpy.data.libraries.load(str(p),link=False) as (a,b):
 b.objects=['mapped far east land actual bank','actual far east retaining shoreline','actual far east bank walk strip']
out={}
for k,o in zip(('land','retaining','walk'),b.objects):
 V=np.array([tuple(o.matrix_world@v.co)for v in o.data.vertices]);F=np.array([tuple(f.vertices)for f in o.data.polygons],dtype=np.int32)
 out[k+'_V']=V;out[k+'_F']=F
 print(k,V.shape,F.shape,V[:12],F[:4])
np.savez('/tmp/1671-far-bank.npz',**out)
