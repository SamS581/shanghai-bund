"""Actual new physical mesh and UV hash across all three mode scenes."""
from pathlib import Path
import bpy,sys,numpy as np,json,hashlib
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];o=bpy.context.scene.objects['1999 source-aligned central facade physical relief'];m=o.data
v=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',v);l=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',l);u=np.empty(len(m.loops)*2,np.float32);m.uv_layers.active.data.foreach_get('uv',u);M=np.asarray(o.matrix_world,np.float32)
rep={'vertices':len(m.vertices),'faces':len(m.polygons),'meshUVTransformSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+u.tobytes()+M.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)};(R/f'asia-club-wall0-physical-relief-{mode}-geometry-public.json').write_text(json.dumps(rep,indent=2));print(mode,rep,flush=True)
