"""Propagate qualified representative plaza activity geometry into day/night.
Exact world mesh hashes; no dynamic identity claims."""
import bpy,numpy as np,json,hashlib,sys
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene
# Source geometry is the verified candidate; only the specifically added
# anonymous visitor and modeled planter objects, not entire dusk scene.
prefix=('1991 lower plaza anonymous representative visitor','1991 source-informed white curb flower planters')
if mode!='dusk':
 with bpy.data.libraries.load(str(O/'signal-dusk-lower-plaza-activity-1991-selected.blend'),link=False)as (src,dst):
  dst.objects=[n for n in src.objects if n.startswith(prefix)]
 for o in dst.objects:
  if o:s.collection.objects.link(o)
objs=[o for o in s.objects if o.name.startswith(prefix) and o.type=='MESH']
assert len(objs)>0
bpy.context.view_layer.update();records={}
for o in objs:
 v=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');records[o.name]={'sha':hashlib.sha256(v.tobytes()).hexdigest(),'vertices':len(v)}
(O/f'lower-plaza-activity-{mode}-public.json').write_text(json.dumps({'mode':mode,'limits':'Shared representative static anonymous adults and source-inspired planter row; exact world geometry hashes; no identity reconstruction or exact occupancy claim.','objects':records},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-lower-plaza-activity-1991-selected.blend'))
