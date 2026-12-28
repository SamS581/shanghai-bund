"""Read-only actual packed tile/mesh and instance pose fingerprint for the
three existing supported licensed scans. Preserve placements, exact original
mesh and UV and verify every used image tile is packed."""
import bpy,numpy as np,json,hashlib,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';tag=sys.argv[-1];D=json.loads((R/'visitor-native-detail-selection-private.json').read_text());A=json.loads((R/'visitor-native-detail-route-views-private.json').read_text());names=[D['object']]
for row in A['visibleAssets']:
 if row['object'] not in names:names.append(row['object'])
 if len(names)>=3:break
res=[];deps=bpy.context.evaluated_depsgraph_get()
for name in names:
 o=bpy.data.objects[name];m=o.data;V=np.array([list(v.co)for v in m.vertices],dtype='<f4');L=np.array([l.vertex_index for l in m.loops],dtype='<i4');orig=m.uv_layers.active;UV=np.array([list(v.uv)for v in orig.data],dtype='<f4');poses=[]
 for ins in deps.object_instances:
  if ins.object.name==o.name:poses.append(np.array(ins.matrix_world,dtype='<f4').tobytes().hex())
 keys=sorted(poses);mats=[]
 for mat in m.materials:
  for n in mat.node_tree.nodes:
   if n.type!='TEX_IMAGE' or not n.image:continue
   im=n.image;mats.append({'textureSize':list(im.size),'packed':bool(im.packed_file),'SHA256':hashlib.sha256(im.packed_file.data).hexdigest()if im.packed_file else None})
 assert all(q['packed']for q in mats)
 native=[q for q in mats if max(q['textureSize'])<=512];h=hashlib.sha256(V.tobytes()+L.tobytes()+UV.tobytes()).hexdigest();res.append({'faces':len(m.polygons),'vertices':len(V),'originalUVandLocalMeshSHA256':h,'instanceCount':len(keys),'instanceWorldTransformsSHA256':hashlib.sha256(''.join(keys).encode()).hexdigest(),'nativePackedTiles':len(native),'nativePackedTileSHA256':hashlib.sha256(''.join(sorted(q['SHA256']for q in native)).encode()).hexdigest()})
print(res,flush=True);(R/f'visitor-native-batch-{tag}-fingerprint-public.json').write_text(json.dumps(res,indent=2))
