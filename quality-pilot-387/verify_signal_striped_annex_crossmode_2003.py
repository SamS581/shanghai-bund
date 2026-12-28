"""Exact geometry, topology, material assignment and source UV hashes of
actual Signal Tower mesh across physical lighting modes."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];o=bpy.data.objects['1651 Signal Tower source-constrained'];m=o.data;v=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',v);l=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',l);mi=np.empty(len(m.polygons),np.int32);m.polygons.foreach_get('material_index',mi);M=np.array(o.matrix_world,np.float64);uv=m.uv_layers.get('2003 source-aligned annex wall UV');u=np.empty(len(m.loops)*2,np.float32)
if uv:uv.data.foreach_get('uv',u)
else:u.fill(0)
rep={'mode':mode,'vertices':len(m.vertices),'faces':len(m.polygons),'uvPresent':bool(uv),'geometryMaterialUVTransformSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+mi.tobytes()+u.tobytes()+M.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)}
(R/f'northern-striped-annex-{mode}-geometry-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
