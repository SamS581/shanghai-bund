"""Reconstruct the previously verified optional crowd from CP944 placement report
after an ephemeral cloud reset. Exact scene instance matrices, original fixtures
preserved, collection hidden by default. No claim of identical packed byte stream."""
import bpy,json,numpy as np,hashlib
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-crowd-1953';R=json.load(open(O/'north-crowd-render-public.json'));s=bpy.context.scene
assert R['optionalHiddenDefault'] and R['placedCount']==25
coll=bpy.data.collections.new('1956 optional anonymous northern promenade crowd');s.collection.children.link(coll)
for p in R['placements']:
 assert bpy.data.objects.get(p['object']) is None
 o=bpy.data.objects.new(p['object'],None);o.instance_type='COLLECTION';o.instance_collection=bpy.data.collections[p['asset']];coll.objects.link(o);o.location=p['position'];o.rotation_euler=p['rotation'];o.scale=p['scale']
bpy.context.view_layer.update()
for p in R['placements']:
 o=bpy.data.objects[p['object']];assert hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').tobytes()).hexdigest()==p['matrixSHA256'],o.name
coll.hide_render=True;bpy.context.view_layer.update();assert len(coll.objects)==25
out={'limits':'Recovered existing 25 verified anonymous instance transforms, exact matrices from CP944 report; no new independent render or identical bytes claim. Default hidden; original CP944 renders remain prior evidence.','matches':25,'optionalHidden':coll.hide_render}
(O/'north-crowd-restored-exact-transforms-public.json').write_text(json.dumps(out,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-optional-density-1956.blend'))
