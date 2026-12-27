"""Hash exact selected tower/body and visual roof geometry from packed source."""
import bpy,json,hashlib,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-integrated-1953'
def record(a):
 m=a.data;v=np.asarray([tuple(x.co) for x in m.vertices],dtype='<f4');idx=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4');length=np.asarray([len(p.vertices) for p in m.polygons],dtype='<i4');mat=np.asarray([p.material_index for p in m.polygons],dtype='<i4')
 return {'name':a.name,'geometrySHA256':hashlib.sha256(v.tobytes()+idx.tobytes()+length.tobytes()+mat.tobytes()).hexdigest(),'matrixSHA256':hashlib.sha256(np.asarray(a.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons)}
bpy.context.view_layer.update();a=[o for o in bpy.context.scene.objects if o.type=='MESH' and (o.name.startswith('1952 north construction')or o.name.startswith('1953 source-bounded visual roof'))];assert len(a)>5
(O/'tower-shared-geometry-hashes-public.json').write_text(json.dumps(sorted([record(x) for x in a],key=lambda x:x['name']),indent=2));print('exact source objects',len(a))
