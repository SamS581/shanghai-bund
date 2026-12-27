"""Select soft source/physical stone hybrid, keep identical terrain mesh
across day/dusk/night. Direct dusk photo layer disabled in other modes."""
import bpy,json,hashlib,numpy as np,sys
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];name='1990 lower plaza calibrated observed surface'
if mode!='dusk':
 with bpy.data.libraries.load(str(O/'signal-dusk-lower-plaza-1990-selected.blend'),link=False) as (src,dst):dst.objects=[name]
 o=dst.objects[0];bpy.context.scene.collection.objects.link(o)
else:o=bpy.data.objects[name]
m=o.data.materials[0];assert 'scanned and observed dusk hybrid' in m.name
m.node_tree.nodes['Dusk photo mix amount'].inputs[1].default_value=.45 if mode=='dusk' else 0.
# Remove only unselected materials generated for this trial, not source data.
for x in list(bpy.data.materials):
 if x.name in ['1990 lower plaza observed alpha and physical mix','1990 lower plaza inferred PBR pavers','1990 lower plaza CC0 scanned PBR pavers']:
  x.use_fake_user=False
  if x.users==0:bpy.data.materials.remove(x)
for x in list(bpy.data.images):
 if x.users==0 and x.name.startswith(('lower-plaza-pbr-','lower-plaza-alternate-','lower-plaza-actual-observed')):bpy.data.images.remove(x)
bpy.context.view_layer.update()
P=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4')
report={'mode':mode,'geometrySHA256':hashlib.sha256(P.tobytes()).hexdigest(),'vertices':len(P),'quads':len(o.data.polygons),'duskPhotoMix':float(m.node_tree.nodes['Dusk photo mix amount'].inputs[1].default_value),'limits':'Exact same existing terrain surface footprint and anti-z-fight 18mm offset; physically shaded scan in all modes; direct observed dusk disabled in day/night.'}
(O/f'lower-plaza-selected-{mode}-public.json').write_text(json.dumps(report,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-lower-plaza-1990-selected.blend'))
