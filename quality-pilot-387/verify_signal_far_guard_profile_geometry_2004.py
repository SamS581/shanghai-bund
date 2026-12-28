"""Fingerprint the measured guard profile objects and bounded deck geometry
in reopened lighting-mode scenes. Existing route and railing untouched."""
import bpy,numpy as np,sys,hashlib,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene
objects=sorted((o for o in s.objects if o.name.startswith('2004 source profile far guard ') or o.name=='2004 source-anchored bounded upper guard edge infill'),key=lambda o:o.name);assert len(objects)==22
res={}
for o in objects:
 m=o.data;v=np.array([tuple(o.matrix_world@p.co)for p in m.vertices],dtype='<f4');l=np.array([x.vertex_index for x in m.loops],dtype='<i4');mi=np.array([p.material_index for p in m.polygons],dtype='<i4')
 res[o.name]={'vertices':len(v),'faces':len(m.polygons),'meshSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+mi.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)}
assert all(not x['hideRender'] for x in res.values())
(R/f'northern-upper-deck-far-guard-profile-{mode}-geometry-public.json').write_text(json.dumps(res,indent=2));print('verified',len(res),'visible objects',flush=True)
