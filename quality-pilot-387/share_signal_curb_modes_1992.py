"""Select source-informed continuous curb shape and corrected planter row.
Exact shared world geometry in day/dusk/night, old provisional row hidden.
Existing primary walkway and lower-plaza ground height unchanged."""
import bpy,numpy as np,json,hashlib,sys
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene
names=['1992 source-informed lower plaza curb extension','1992 source-informed low stone curb','1992 source-informed corrected white curb flower planters']
if mode!='dusk':
 with bpy.data.libraries.load(str(O/'signal-dusk-lower-plaza-curb-1992-selected.blend'),link=False) as (src,dst):
  assert all(n in src.objects for n in names);dst.objects=list(names)
 for o in dst.objects:s.collection.objects.link(o)
old=s.objects['1991 source-informed white curb flower planters'];old.hide_render=True;old.hide_set(True)
objs=[s.objects[n]for n in names];bpy.context.view_layer.update();records={}
for o in objs:
 P=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');records[o.name]={'worldGeometrySHA256':hashlib.sha256(P.tobytes()).hexdigest(),'vertices':len(P),'polygons':len(o.data.polygons)}
(O/f'lower-plaza-curb-selected-{mode}-public.json').write_text(json.dumps({'mode':mode,'limits':'Exact same source-informed curb extension, representative approximate curb/plants, prior planter row hidden, primary walking geometry unchanged. No claim independently surveyed surface elevations.','objects':records},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-lower-plaza-curb-1992-selected.blend'))
