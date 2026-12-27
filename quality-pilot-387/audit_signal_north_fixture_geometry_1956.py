"""Exact shared public geometry and matrix hashes for selected source-bound fixtures."""
import bpy,json,hashlib,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954'
prefix=('1955 service cart ','1955 magenta shade ','1956 lit vendor cabinet ')
def record(a):
 m=a.data;v=np.asarray([tuple(x.co)for x in m.vertices],dtype='<f4');idx=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4');length=np.asarray([len(p.vertices)for p in m.polygons],dtype='<i4');mat=np.asarray([p.material_index for p in m.polygons],dtype='<i4')
 mods=[(x.type,float(x.width)if x.type=='BEVEL'else float(x.thickness)if x.type=='SOLIDIFY'else 0)for x in a.modifiers]
 return {'name':a.name,'geometrySHA256':hashlib.sha256(v.tobytes()+idx.tobytes()+length.tobytes()+mat.tobytes()).hexdigest(),'matrixSHA256':hashlib.sha256(np.asarray(a.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons),'modifiers':mods}
bpy.context.view_layer.update();a=[ob for ob in bpy.context.scene.objects if ob.type=='MESH'and ob.name.startswith(prefix)];assert len(a)>35
(O/'fixtures-shared-geometry-hashes-public.json').write_text(json.dumps(sorted([record(x)for x in a],key=lambda x:x['name']),indent=2));print('shared fixtures',len(a))
