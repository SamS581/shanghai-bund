"""Read-only exact geometry check across actual saved mode candidates."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene;out={}
for o in s.objects:
 if o.type!='MESH' or not o.name.startswith('1947 inferred northern tree '):continue
 p=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',p)
 idx=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',idx)
 matrix=np.asarray(o.matrix_world,dtype=np.float32);out[o.name]={'vertices':len(o.data.vertices),'faces':len(o.data.polygons),'localGeometrySHA256':hashlib.sha256(p.tobytes()+idx.tobytes()+matrix.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)}
(R/f'northern-canopy-{mode}-strict-geometry-public.json').write_text(json.dumps({'objects':out},indent=2))
print('Exact tree geometry audit',mode,len(out),flush=True)
