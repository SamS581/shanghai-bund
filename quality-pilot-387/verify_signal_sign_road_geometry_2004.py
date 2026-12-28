"""Reopened scene fingerprint for exact sign and paint mesh geometry."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];names=('2004 source-measured grounded wayfinding sign','2004 corroborated three partial roadway marking strips');res={}
for name in names:
 o=bpy.data.objects[name];m=o.data;v=np.array([tuple(o.matrix_world@x.co)for x in m.vertices],dtype='<f4');loops=np.array([x.vertex_index for x in m.loops],dtype='<i4');mi=np.array([p.material_index for p in m.polygons],dtype='<i4');uv=np.array([tuple(x.uv) for x in m.uv_layers.active.data],dtype='<f4')if m.uv_layers.active else np.empty(0,dtype='<f4')
 res[name]={'vertices':len(v),'faces':len(m.polygons),'meshUVSHA256':hashlib.sha256(v.tobytes()+loops.tobytes()+mi.tobytes()+uv.tobytes()).hexdigest(),'hideRender':bool(o.hide_render)}
 if name.startswith('2004 source-measured'):
  ims=[n.image for m in o.data.materials if m and m.use_nodes for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
  assert len(ims)==1 and ims[0].packed_file
  res[name]['packedSourceTextureSHA256']=hashlib.sha256(ims[0].packed_file.data).hexdigest()
assert all(not x['hideRender'] for x in res.values());(R/f'northern-sign-road-{mode}-geometry-public.json').write_text(json.dumps(res,indent=2));print(res,flush=True)
