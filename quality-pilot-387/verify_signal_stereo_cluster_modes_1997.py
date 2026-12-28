"""Exact new object mesh/matrix verification across three copied modes."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];out={}
for o in bpy.context.scene.objects:
 if o.type!='MESH' or not o.name.startswith('1997 source-supported lower canopy cluster'):continue
 p=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',p);ix=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',ix);M=np.asarray(o.matrix_world,np.float32)
 out[o.name]={'vertices':len(o.data.vertices),'faces':len(o.data.polygons),'geometrySHA256':hashlib.sha256(p.tobytes()+ix.tobytes()+M.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)}
assert len(out)==2
(R/f'northern-stereo-cluster-{mode}-geometry-public.json').write_text(json.dumps(out,indent=2));print(mode,out,flush=True)
