"""Exact mesh/transform/material-index hashes for local selected infill
and inferred tree branch/crown geometry, across lighting modes."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];objects=['2002 landward corroborated connected raised turf infill']+[f'1947 inferred northern tree {j:02d} {kind}'for j in (3,4,5)for kind in ('leaves','branches')];out={}
for name in objects:
 o=bpy.data.objects[name];m=o.data;v=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',v);l=np.empty(len(m.loops),np.int32);m.loops.foreach_get('vertex_index',l);mi=np.empty(len(m.polygons),np.int32);m.polygons.foreach_get('material_index',mi);M=np.array(o.matrix_world,np.float64);out[name]={'meshMaterialTransformSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+mi.tobytes()+M.tobytes()).hexdigest(),'vertices':len(m.vertices),'faces':len(m.polygons),'hideRender':bool(o.hide_render)}
(R/f'northern-landward-refine-{mode}-geometry-public.json').write_text(json.dumps(out,indent=2));print(mode,len(out),'verified',flush=True)
