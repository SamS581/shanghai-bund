"""Exact selected north tree instance matrices and prototype mesh hashes for mode parity."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-canopy-render-1947';s=bpy.context.scene
def h(m):
 v=np.empty(len(m.vertices)*3,dtype='<f4');m.vertices.foreach_get('co',v);f=np.empty(len(m.loops),dtype='<i4');m.loops.foreach_get('vertex_index',f);return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
proto=[o for o in s.objects if o.name.startswith('1820 connected tree ')or o.name.startswith('1820 irregular tree ')];out=[]
for o in s.objects:
 if not o.name.startswith('1947 inferred northern tree'):continue
 p=[p for p in proto if p.data==o.data];assert len(p)==1,p
 out.append({'name':o.name,'prototype':p[0].name,'matrixWorld':[list(v)for v in o.matrix_world],'location':list(o.location),'rotationMode':o.rotation_mode,'rotationEuler':list(o.rotation_euler),'rotationQuaternion':list(o.rotation_quaternion),'rotationAxisAngle':list(o.rotation_axis_angle),'scale':list(o.scale),'deltaLocation':list(o.delta_location),'deltaRotationEuler':list(o.delta_rotation_euler),'deltaRotationQuaternion':list(o.delta_rotation_quaternion),'deltaScale':list(o.delta_scale),'parent':o.parent.name if o.parent else None,'geometrySHA256':h(o.data),'matrixSHA256':hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(o.data.polygons)})
assert len(out)>=8
(O/'north-canopy-instance-hashes-public.json').write_text(json.dumps(out,indent=2));print('exact instances',len(out))
