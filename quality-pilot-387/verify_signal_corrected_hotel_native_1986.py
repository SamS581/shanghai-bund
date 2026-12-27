"""Reopen selected connected hotel scene: exact corrected vertices,
packed native materials, visible source-constrained upper crown plates,
and local physical support diagnostic."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();rep=json.load(open(O/'hotel-connected-warp-public.json'));out={}
for name in rep['meshes']:
 ob=s.objects[name];key='hotel-physical'if name.startswith('1759 ')else name.split('[')[1].split(']')[0].replace(', ','-');q=np.load(O/f'hotel-roof-anchored-{key}-private.npz');a=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);assert np.allclose(a,q['newVertices'],atol=.0001)
 imgs=[]
 for m in ob.data.materials:
  if m.use_nodes:
   for n in m.node_tree.nodes:
    if n.type=='TEX_IMAGE'and n.image:imgs.append(n.image)
 if key!='hotel-physical':assert len(imgs)==1 and imgs[0].packed_file
 out[name]={'vertices':len(a),'worldGeometrySHA256':hashlib.sha256(a.astype('<f4').tobytes()).hexdigest(),'packedNativeImages':len([i for i in imgs if i.packed_file])}
crown=[]
for k in range(3):
 o=s.objects[f'1986 actual upper crown native face crown-{k}'];im=next(n.image for n in o.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE');assert im.packed_file;crown.append({'name':o.name,'visible':not o.hide_render,'size':list(im.size)})
(O/'hotel-corrected-native-reopen-public.json').write_text(json.dumps({'limits':'Exact corrected connected hotel geometry and packed source photographs on physical visible surfaces. Does not certify architectural structure or measured interior.','physicalMeshes':out,'crownFaces':crown},indent=2));print('VERIFIED',len(out),len(crown),flush=True)
