"""Read-only geometry and original UV fingerprints plus tile assignment audit."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1]
o=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=o.data
v=np.array([tuple(o.matrix_world@x.co) for x in m.vertices],dtype='<f4')
f=np.array([x.vertex_index for x in m.loops],dtype='<i4');bounds=np.array([[p.loop_start,p.loop_total] for p in m.polygons],dtype='<i4')
old=m.uv_layers.active_render if hasattr(m.uv_layers,'active_render') else next(x for x in m.uv_layers if x.active_render)
old_uv=np.array([tuple(u.uv) for u in old.data],dtype='<f4')
hashes={'meshSHA256':hashlib.sha256(v.tobytes()+f.tobytes()+bounds.tobytes()).hexdigest(),'originalUVSHA256':hashlib.sha256(old_uv.tobytes()).hexdigest(),'vertices':len(v),'faces':len(bounds)}
if 'Native source tile UV' in m.uv_layers:
 new=m.uv_layers['Native source tile UV'];uv=np.array([tuple(u.uv) for u in new.data],dtype='<f4')
 idx=np.array([p.material_index for p in m.polygons],dtype='<i4');ims=[]
 for n in sorted(set(idx)):
  mat=m.materials[n];image=mat.node_tree.nodes['Image Texture'].image
  assert max(image.size)<=512 and image.packed_file
  ims.append(image.size[:])
 hashes.update({'tileUVSHA256':hashlib.sha256(uv.tobytes()).hexdigest(),'assignmentSHA256':hashlib.sha256(idx.tobytes()).hexdigest(),'activeOriginalUV':old.name!='Native source tile UV','allPhotoTilesPacked':True,'maxTileDimension':max(max(x) for x in ims),'tileMaterials':len(ims)})
 print(hashes,flush=True)
(R/f'upper-paving-native-tiles-{mode}-fingerprint-public.json').write_text(json.dumps(hashes,indent=2))
