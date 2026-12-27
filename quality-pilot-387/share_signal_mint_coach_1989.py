"""Propagate the same selected CC0 representative scenic coach into all modes."""
import bpy,sys,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];name='1989 CC0 representative lime coach mesh'
if mode!='dusk':
 with bpy.data.libraries.load(str(R/'signal-dusk-mint-coach-1989-trial.blend'),link=False) as (src,dst):
  assert name in src.objects;dst.objects=[name]
 o=dst.objects[0];bpy.context.scene.collection.objects.link(o)
else:o=bpy.data.objects[name]
bpy.context.view_layer.update();assert not o.hide_render
P=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4')
d={'mode':mode,'worldGeometrySHA256':hashlib.sha256(P.tobytes()).hexdigest(),'triangles':len(o.data.polygons),'licensedSource':'https://mint.gg/free-3d-models/coach-tour-bus','limits':'Identical representative static traffic geometry and source-inspired paint across lighting modes; not vehicle operation or exact traffic moment.'}
(R/f'mint-coach-{mode}-reopen-public.json').write_text(json.dumps(d,indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-mint-coach-1989-selected.blend'))
