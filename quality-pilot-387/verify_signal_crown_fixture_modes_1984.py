"""Reopen mode file and verify copied scenic geometry and physical leaf
count; exact import hashes independent of material appearance."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];r=json.load(open(O/f'roadside-shared-{mode}-public.json'));s=bpy.context.scene
def h(o):
 a=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',a);a=a.reshape(-1,3);M=np.array(o.matrix_world);v=np.ascontiguousarray(a@M[:3,:3].T+M[:3,3],dtype='<f4');f=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',f);return hashlib.sha256(v.tobytes()+f.astype('<i4').tobytes()).hexdigest()
assert all(not s.objects[n].hide_render for n in r['meshHashes']) and {n:h(s.objects[n])for n in r['meshHashes']}==r['meshHashes']
assert len(s.objects['1983 new source bounded curved leaf volume'].data.polygons)==390960
out={'mode':mode,'verifiedVisibleMeshes':len(r['meshHashes']),'exactGeometryHashes':True,'leafTriangles':390960};(O/f'roadside-shared-{mode}-reopen-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
