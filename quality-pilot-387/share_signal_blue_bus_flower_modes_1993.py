"""Propagate qualified fuller flowers and representative transit bus. Hide
only audited whole generic proxy instances in all modes; no source deletion."""
import bpy,numpy as np,json,hashlib,sys
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene;names=('1993 source-inspired dense red planter flowers','1993 CC0 representative blue city transit bus')
if mode!='dusk':
 with bpy.data.libraries.load(str(O/'signal-dusk-lower-plaza-flowers-bluebus-1993-selected.blend'),link=False)as (src,dst):
  assert all(n in src.objects for n in names);dst.objects=list(names)
 for o in dst.objects:s.collection.objects.link(o)
replace=json.load(open(O/'blue-transit-replace-proxies-private.json'))['replaceWholeGenericRoots']
for n in replace:
 o=s.objects[n];assert o.type=='EMPTY';o.hide_render=True;o.hide_set(True)
bpy.context.view_layer.update();d={}
for name in names:
 o=s.objects[name];P=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');d[name]={'worldGeometrySHA256':hashlib.sha256(P.tobytes()).hexdigest(),'vertices':len(P)}
(O/f'blue-transit-flower-{mode}-public.json').write_text(json.dumps({'mode':mode,'limits':'Same source-inspired scenery across lighting modes. Existing whole generic proxy instances hidden, not deleted. Static representatives only.','replacedGenericRootCount':len(replace),'objects':d},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-lower-plaza-flowers-bluebus-1993-selected.blend'))
