"""Freeze observed-only candidate once independently evaluated."""
import bpy,numpy as np,hashlib,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
records={}
for m in bpy.data.materials:
 if m.use_nodes and m.name.startswith('1988 dusk lower') and m.node_tree.nodes.get('Historical fallback toggle'):
  m.node_tree.nodes['Historical fallback toggle'].outputs[0].default_value=0.
  mix=next(n for n in m.node_tree.nodes if n.type=='MIX_RGB')
  for l in list(mix.inputs[0].links):m.node_tree.links.remove(l)
  mix.inputs[0].default_value=1.
for o in bpy.data.objects:
 if o.name.startswith('1988 exact physical aligned lower'):
  records[o.name.rsplit(' ',1)[-1]]=hashlib.sha256(np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4').tobytes()).hexdigest()
expected=json.load(open(R/'hotel-lower-dusk-build-public.json'))['faces']
assert records=={k:v['worldGeometrySHA256'] for k,v in expected.items()}
assert len(records)==3
(R/'hotel-lower-dusk-selection-public.json').write_text(json.dumps({'selection':'Observed-only. Historic recolor not selected; lower polygon error worsened in reserve 64. All three exact world geometry hashes retained.','worldGeometrySHA256':records},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-dusk-lower-hotel-1988-selected.blend'))
